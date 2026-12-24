"""Record public Hyperliquid market data around the clock.

Messages are saved exactly as they arrive, with the local arrival time, so a parsing
mistake later can never lose data. Read-only: this module only subscribes to public feeds.
"""

import asyncio
import fcntl
import gzip
import json
import logging
import os
import shutil
import signal
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

URL = "wss://api.hyperliquid.xyz/ws"
FEEDS = ("bbo", "trades", "activeAssetCtx")
MARKET = ("bbo", "trades")
SEC = 1_000_000_000
HOUR_US = 3_600_000_000
WARN_GB, STOP_GB = 20, 10
log = logging.getLogger("skew.record")


class HourlyWriter:
    """One gzip file per hour and per start. `.part` marks a file that was not closed."""

    def __init__(self, root: Path, clock: Callable[[], int] | None = None):
        self._root = root
        self._clock = clock or time.time_ns
        self._file = None
        self._hour = None

    def write(self, recv_ns: int, raw: str) -> None:
        hour = recv_ns // (3600 * SEC)
        if hour != self._hour:
            self.close()
            self._open(recv_ns)
            self._hour = hour
        self._file.write(f"{recv_ns} {raw}\n".encode())
        if self._clock() - self._flushed >= 5 * SEC:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._flushed = self._clock()

    def _open(self, recv_ns: int) -> None:
        t = datetime.fromtimestamp(recv_ns // SEC, UTC)
        self._path = self._root / f"{t:%Y-%m-%d}" / f"{t:%H}-{recv_ns}.jsonl.gz"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = gzip.open(f"{self._path}.part", "xb", compresslevel=6)  # x: never overwrite
        self._flushed = self._clock()

    def close(self) -> None:
        if self._file:
            self._file.close()
            os.rename(f"{self._path}.part", self._path)
        self._file = self._hour = None


def _began_ns(path: Path) -> int:
    return int(path.name.split("-")[1].split(".")[0])


def _files(day_dir: Path) -> list[Path]:
    return sorted(day_dir.glob("*.jsonl.gz*"), key=_began_ns)


def _read_file(path: Path) -> Iterator[str]:
    with gzip.open(path, "rb") as f:
        try:
            for line in f:
                if line.endswith(b"\n"):
                    yield line[:-1].decode()
        except (EOFError, zlib.error):
            log.warning("%s ends early", path)


def read_lines(day_dir: Path) -> Iterator[str]:
    """Yield "<recv_ns> <raw json>" lines in recording order, up to any cut-off point."""
    for path in _files(day_dir):
        yield from _read_file(path)


class ContextThrottle:
    """Funding and open interest change slowly, so keep one update per coin per minute."""

    def __init__(self):
        self._last: dict[str, int] = {}

    def keep(self, coin: str, recv_ns: int) -> bool:
        if recv_ns - self._last.get(coin, 0) < 60 * SEC:
            return False
        self._last[coin] = recv_ns
        return True


def _last_market_ns(root: Path) -> int | None:
    for day in sorted(root.glob("????-??-??"), reverse=True):
        for path in reversed(_files(day)):
            last = None
            for line in _read_file(path):
                recv, raw = line.split(" ", 1)
                if json.loads(raw)["channel"] in MARKET:
                    last = int(recv)
            if last:
                return last
    return None


class _Recorder:
    def __init__(self, coins, root, silence_s, confirm_s, ping_s, disk_s, free_gb):
        self.subs = [(feed, coin) for coin in coins for feed in FEEDS]
        self.root, self.free_gb = root, free_gb
        self.silence_ns, self.confirm_ns = int(silence_s * SEC), int(confirm_s * SEC)
        self.ping_ns, self.disk_ns = int(ping_s * SEC), int(disk_s * SEC)
        self.writer, self.throttle = HourlyWriter(root), ContextThrottle()
        self.gap: str | None = "start"
        self.last_market = _last_market_ns(root) or time.time_ns()
        self.confirmed_once = False

    def _log_gap(self, end_ns: int) -> None:
        row = {"start": self.last_market // 1000, "end": end_ns // 1000, "why": self.gap or "silence"}
        with open(self.root / "gaps.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log.info("gap %s", row)
        self.gap = None

    def _save(self, recv: int, raw: str, waiting: set) -> None:
        msg = json.loads(raw)
        channel = msg["channel"]
        if channel in MARKET:
            if self.gap or recv - self.last_market > self.silence_ns:
                self._log_gap(recv)
            self.last_market = recv
            self.writer.write(recv, raw)
        elif channel == "activeAssetCtx":
            if self.throttle.keep(msg["data"]["coin"], recv):
                self.writer.write(recv, raw)
        elif channel == "subscriptionResponse":
            sub = msg["data"]["subscription"]
            waiting.discard((sub["type"], sub["coin"]))
        elif channel != "pong":
            log.error("unexpected message: %s", raw[:300])

    async def session(self, ws) -> bool:
        """Record one connection. True means stop for good, False means reconnect."""
        for feed, coin in self.subs:
            sub = {"type": feed, "coin": coin}
            await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))
        waiting, checking = set(self.subs), True
        began = pinged = time.time_ns()
        checked = 0
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), min(1.0, self.silence_ns / SEC / 4))
                self._save(time.time_ns(), raw, waiting)
            except TimeoutError:
                pass
            now = time.time_ns()
            if checking and not waiting:
                log.info("all %d feeds confirmed", len(self.subs))
                self.confirmed_once, checking = True, False
            elif checking and now - began > self.confirm_ns:
                message = f"feeds not confirmed: {sorted(waiting)}"
                if not self.confirmed_once:
                    raise RuntimeError(message)
                log.error(message)  # one lost coin must not stop the others mid-run
                checking = False
            if now - max(began, self.last_market) > self.silence_ns:
                self.gap = self.gap or "silence"
                return False
            if now - pinged > self.ping_ns:
                await ws.send('{"method":"ping"}')
                pinged = now
            if now - checked > self.disk_ns:
                checked, free = now, self.free_gb()
                if free < STOP_GB:
                    log.error("stopping: %.1f GB free", free)
                    return True
                if free < WARN_GB:
                    log.warning("low disk: %.1f GB free", free)


async def record(
    coins: list[str],
    root: Path,
    url: str = URL,
    stop: asyncio.Event | None = None,
    silence_s: float = 10,
    confirm_s: float = 30,
    free_gb: Callable[[], float] | None = None,
    ping_s: float = 30,
    disk_s: float = 60,
    retry_s: float = 1,
) -> None:
    """Record until `stop` is set or the disk runs low, reconnecting as often as needed."""
    root.mkdir(parents=True, exist_ok=True)
    free_gb = free_gb or (lambda: shutil.disk_usage(root).free / 1e9)
    with open(root / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # two recorders would save everything twice
        recorder = _Recorder(coins, root, silence_s, confirm_s, ping_s, disk_s, free_gb)

        async def run() -> None:
            # Retry every connection failure: an overnight run must outlive any outage.
            async for ws in connect(url, max_size=2**24, process_exception=lambda e: None):
                try:
                    if await recorder.session(ws):
                        return
                except ConnectionClosed as e:
                    log.warning("disconnected: %s", e)
                    recorder.gap = recorder.gap or "disconnect"
                await asyncio.sleep(retry_s)

        tasks = [asyncio.create_task(run()), asyncio.create_task((stop or asyncio.Event()).wait())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            recorder.writer.close()


def _count(path: Path, start_us: int, end_us: int) -> tuple[Counter, np.ndarray, int]:
    messages, lags, last = Counter(), [], 0
    for line in _read_file(path):
        recv, raw = line.split(" ", 1)
        recv = int(recv) // 1000
        if not start_us <= recv <= end_us:
            continue
        msg = json.loads(raw)
        data = msg["data"][0] if msg["channel"] == "trades" else msg["data"]
        messages[data["coin"]] += 1
        if msg["channel"] in MARKET:
            last = recv
        if msg["channel"] == "bbo":
            lags.append(recv / 1000 - data["time"])
    return messages, np.array(lags), last


def health(root: Path, start_us: int, end_us: int) -> dict:
    """How complete a stretch of recording is. Reports counts and delays, never prices."""
    paths = [p for day in sorted(root.glob("????-??-??")) for p in _files(day)]
    paths = [p for p in paths if start_us // HOUR_US <= _began_ns(p) // 1000 // HOUR_US <= end_us // HOUR_US]
    with ProcessPoolExecutor(4) as pool:
        n = len(paths)
        parts = list(pool.map(_count, paths, [start_us] * n, [end_us] * n))
    lags = np.concatenate([p[1] for p in parts] or [np.array([])])
    lags = lags[lags < 5000]  # quiet coins resend an old quote on connect
    rows = [json.loads(x) for x in (root / "gaps.jsonl").read_text().splitlines()]
    spans = [(max(g["start"], start_us), min(g["end"], end_us)) for g in rows]
    last = max([p[2] for p in parts] or [0]) or start_us
    if end_us - last > 10_000_000 and not any(a <= last < b for a, b in spans):
        spans.append((last, end_us))  # a stopped recorder cannot log its own silence
    spans = [(a, b) for a, b in spans if b > a]
    hours = (end_us - start_us) / 3.6e9
    return {
        "hours": hours,
        "gaps": len(spans),
        "gap_seconds": sum(b - a for a, b in spans) / 1e6,
        "messages": dict(sorted(sum((p[0] for p in parts), Counter()).items())),
        "lag_ms_p50": float(np.median(lags)) if len(lags) else None,
        "lag_ms_p99": float(np.quantile(lags, 0.99)) if len(lags) else None,
        "negative_lag_share": float((lags < 0).mean()) if len(lags) else None,
        "gb_per_day": sum(p.stat().st_size for p in paths) / 1e9 * 24 / hours,
        "free_gb": shutil.disk_usage(root).free / 1e9,
    }


def _check_cli(root: Path, hours: float) -> None:
    now = time.time_ns() // 1000
    first = json.loads((root / "gaps.jsonl").read_text().splitlines()[0])["end"]
    result = health(root, max(first, now - int(hours * 3.6e9)), now)
    messages = result.pop("messages")
    for name, value in result.items():
        print(f"{name:20} {value if value is None else round(value, 3)}")
    missing = set(json.loads(Path("configs/coins.json").read_text())["recorded"]) - set(messages)
    print(f"{'coins seen':20} {len(messages)}, missing: {sorted(missing) or 'none'}")
    print(f"{'quietest':20} {sorted(messages.items(), key=lambda kv: kv[1])[:5]}")


async def _run_cli(root: Path) -> None:
    coins = json.loads(Path("configs/coins.json").read_text())["recorded"]
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    log.info("recording %d coins into %s", len(coins), root)
    await record(coins, root, stop=stop)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    match sys.argv[1:]:
        case ["run", *rest]:
            asyncio.run(_run_cli(Path(rest[0] if rest else "data/live")))
        case ["check", *rest]:
            _check_cli(Path("data/live"), float(rest[0]) if rest else 24)
        case _:
            sys.exit("usage: python -m skew.record run [folder] | check [hours]")
