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
HEALTHY_S = 60  # a session this long resets the reconnect wait
CONNECTED = '{"channel":"connected"}'  # our own marker: old trades are resent after it
log = logging.getLogger("skew.record")


class FeedRefused(RuntimeError):
    """The server never confirmed some feeds, so the coin list or the format is wrong."""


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

    def abandon(self) -> None:
        """After a file error: leave the `.part` file as it is and start a new one."""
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
        except (EOFError, zlib.error, gzip.BadGzipFile):
            log.warning("%s ends early", path)


def read_lines(day_dir: Path) -> Iterator[str]:
    """Yield "<recv_ns> <raw json>" lines in recording order, up to any cut-off point."""
    for path in _files(day_dir):
        yield from _read_file(path)


def read_gaps(root: Path) -> list[dict]:
    """Logged gaps in microseconds. Rows with a `coin` concern that coin only."""
    path, rows = root / "gaps.jsonl", []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("skipping a damaged row in %s", path)
    return rows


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
        self.silence_s, self.confirm_s, self.ping_s, self.disk_s = silence_s, confirm_s, ping_s, disk_s
        self.writer, self.throttle = HourlyWriter(root), ContextThrottle()
        self.gap: str | None = "start"
        self.last_market = _last_market_ns(root) or time.time_ns()
        self.heard = time.monotonic()  # silence needs both clocks: this one stops while asleep
        self.confirmed_once = False
        self.waiting: set[tuple[str, str]] = set()
        self.lost: dict[tuple[str, str], int] = {}

    def _log_gap(self, start_ns: int, end_ns: int, why: str, **extra) -> None:
        row = {"start": start_ns // 1000, "end": end_ns // 1000, "why": why} | extra
        path = self.root / "gaps.jsonl"
        torn = path.exists() and path.read_bytes()[-1:] not in (b"", b"\n")
        with open(path, "a") as f:
            f.write(("\n" if torn else "") + json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        log.info("gap %s", row)

    def _found(self, sub: tuple[str, str], now_ns: int) -> None:
        if sub in self.lost:
            self._log_gap(self.lost.pop(sub), now_ns, f"{sub[0]} refused", coin=sub[1])

    def _save(self, recv: int, raw: str) -> None:
        try:
            msg = json.loads(raw)
            channel = msg["channel"]
            if channel == "activeAssetCtx" and not self.throttle.keep(msg["data"]["coin"], recv):
                return
            if channel == "subscriptionResponse":
                sub = msg["data"]["subscription"]
                sub = (sub["type"], sub["coin"])
                self.waiting.discard(sub)
                self._found(sub, recv)
                return
        except (ValueError, KeyError, TypeError):
            log.error("unreadable message: %.300r", raw)
            self.writer.write(recv, json.dumps({"channel": "unreadable", "raw": str(raw)}))
            return
        if channel == "pong":
            return
        if channel in MARKET:
            if self.gap or recv - self.last_market > self.silence_s * SEC:
                self._log_gap(self.last_market, recv, self.gap or "silence")
                self.gap = None
            self.last_market, self.heard = recv, time.monotonic()
        elif channel != "activeAssetCtx":
            log.error("unexpected message: %.300s", raw)
        self.writer.write(recv, raw)

    async def _subscribe(self, ws, subs) -> None:
        for feed, coin in subs:
            sub = {"type": feed, "coin": coin}
            await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))

    def _check_confirmed(self, began_ns: int) -> None:
        if not self.waiting:
            return
        if not self.confirmed_once:
            raise FeedRefused(f"feeds not confirmed: {sorted(self.waiting)}")
        # One refused coin must not stop the others mid-run, so log it and keep asking.
        log.error("feeds not confirmed, asking again: %s", sorted(self.waiting))
        for sub in self.waiting:
            self.lost.setdefault(sub, began_ns)

    async def session(self, ws) -> bool:
        """Record one connection. True means stop for good, False means reconnect."""
        began_ns, now = time.time_ns(), time.monotonic()
        self.heard = asked = pinged = now
        checked = now - self.disk_s
        self.writer.write(began_ns, CONNECTED)
        self.waiting = set(self.subs)
        await self._subscribe(ws, self.subs)
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), min(1.0, self.silence_s / 4))
                self._save(time.time_ns(), raw)
            except TimeoutError:
                pass
            now = time.monotonic()
            if not self.waiting and not self.confirmed_once:
                log.info("all %d feeds confirmed", len(self.subs))
                self.confirmed_once = True
            if now - asked >= self.confirm_s:
                asked = now
                self._check_confirmed(began_ns)
                await self._subscribe(ws, sorted(self.waiting))
            asleep = time.time_ns() - max(began_ns, self.last_market) > self.silence_s * SEC
            if self.confirmed_once and (asleep or now - self.heard > self.silence_s):
                log.warning("no market data for %s s, reconnecting", self.silence_s)
                self.gap = self.gap or "silence"
                return False
            if now - pinged >= self.ping_s:
                await ws.send('{"method":"ping"}')
                pinged = now
            if now - checked >= self.disk_s:
                checked, free = now, self.free_gb()
                if free < STOP_GB:
                    log.error("stopping: %.1f GB free", free)
                    return True
                if free < WARN_GB:
                    log.warning("low disk: %.1f GB free", free)

    def close(self) -> None:
        for sub in list(self.lost):
            self._found(sub, time.time_ns())
        self.writer.close()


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
            wait = retry_s
            async for ws in connect(url, max_size=2**24, process_exception=lambda e: None):
                began = time.monotonic()
                try:
                    if await recorder.session(ws):
                        return
                except FeedRefused:
                    raise
                except ConnectionClosed as e:
                    log.warning("disconnected: %s", e)
                    recorder.gap = recorder.gap or "disconnect"
                except Exception:  # days of data are worth more than a tidy exit
                    log.exception("unexpected error, reconnecting")
                    recorder.gap = "error"
                    recorder.writer.abandon()
                if time.monotonic() - began > HEALTHY_S:
                    wait = retry_s
                await asyncio.sleep(wait)
                wait = min(wait * 2, 60)  # the exchange allows 30 new connections a minute

        tasks = [asyncio.create_task(run()), asyncio.create_task((stop or asyncio.Event()).wait())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            recorder.close()


def _count(path: Path, start_us: int, end_us: int) -> tuple[Counter, dict[str, int], np.ndarray]:
    """Market messages per coin, when each coin was last heard, and quote delays in ms."""
    messages, last, lags = Counter(), {}, []
    for line in _read_file(path):
        recv, raw = line.split(" ", 1)
        recv = int(recv) // 1000
        if not start_us <= recv <= end_us:
            continue
        msg = json.loads(raw)
        if msg["channel"] not in MARKET or not msg["data"]:
            continue
        data = msg["data"][0] if msg["channel"] == "trades" else msg["data"]
        messages[data["coin"]] += 1
        last[data["coin"]] = recv
        if msg["channel"] == "bbo":
            lags.append(recv / 1000 - data["time"])
    return messages, last, np.array(lags)


def health(root: Path, start_us: int, end_us: int) -> dict:
    """How complete a stretch of recording is. Reports counts and delays, never prices."""
    paths = [p for day in sorted(root.glob("????-??-??")) for p in _files(day)]
    first, final = start_us // HOUR_US, end_us // HOUR_US
    paths = [p for p in paths if first <= _began_ns(p) // 1000 // HOUR_US <= final]
    n = len(paths)
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(_count, paths, [start_us] * n, [end_us] * n))
    messages, heard = Counter(), {}
    for counts, last, _ in parts:
        messages.update(counts)
        heard.update(last)
    lags = np.concatenate([p[2] for p in parts] or [np.array([])])
    prompt = lags[lags < 5000]  # quiet coins resend an old quote on connect
    rows = read_gaps(root)
    spans = [(max(g["start"], start_us), min(g["end"], end_us)) for g in rows if "coin" not in g]
    last = max(heard.values(), default=start_us)
    if end_us - last > 10_000_000 and not any(a <= last < b for a, b in spans):
        spans.append((last, end_us))  # a stopped recorder cannot log its own silence
    spans = [(a, b) for a, b in spans if b > a]
    hours = (end_us - start_us) / HOUR_US
    return {
        "hours": hours,
        "gaps": len(spans),
        "gap_seconds": sum(b - a for a, b in spans) / 1e6,
        "coin_gaps": sum("coin" in g and g["end"] > start_us and g["start"] < end_us for g in rows),
        "messages": dict(sorted(messages.items())),
        "silent_minutes": {c: round((end_us - t) / 6e7, 1) for c, t in sorted(heard.items())},
        "lag_ms_p50": float(np.median(prompt)) if len(prompt) else None,
        "lag_ms_p99": float(np.quantile(prompt, 0.99)) if len(prompt) else None,
        "late_share": float((lags >= 5000).mean()) if len(lags) else None,
        "negative_lag_share": float((lags < 0).mean()) if len(lags) else None,
        "gb_per_day": sum(p.stat().st_size for p in paths) / 1e9 * 24 / hours,
        "free_gb": shutil.disk_usage(root).free / 1e9,
    }


def _check_cli(root: Path, hours: float) -> None:
    now = time.time_ns() // 1000
    first = read_gaps(root)[0]["end"]
    result = health(root, max(first, now - int(hours * 3.6e9)), now)
    messages, silent = result.pop("messages"), result.pop("silent_minutes")
    for name, value in result.items():
        print(f"{name:20} {value if value is None else round(value, 3)}")
    missing = set(json.loads(Path("configs/coins.json").read_text())["recorded"]) - set(messages)
    print(f"{'coins seen':20} {len(messages)}, missing: {sorted(missing) or 'none'}")
    print(f"{'fewest messages':20} {sorted(messages.items(), key=lambda kv: kv[1])[:5]}")
    print(f"{'longest silent, min':20} {sorted(silent.items(), key=lambda kv: -kv[1])[:5]}")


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
