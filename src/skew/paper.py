"""Live paper trading: the agent, the best rule and GLFT quoting on the public feed, on paper only.

    python -m skew.paper run          trade until stopped (six processes, one connection each)
    python -m skew.paper status       is it alive, was it in time, and results on training coins
    python -m skew.paper match DAY    replay what it saved that day and compare decisions and profit

Every second it works out its inputs with the replay's own code, from what had arrived by then, and
saves inputs and answers. When a window is over the referee fills the quotes. Held-out coins are
traded too, but only their decisions are saved: no fill, no profit, nothing to look at early.

It cannot show how others would react to our quotes, or our true place in the queue.
"""

import asyncio
import fcntl
import json
import logging
import multiprocessing
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from websockets.asyncio.client import connect

from skew import real_rules as rr
from skew.agent import load
from skew.data import DAY_US, Day, _config, load_day
from skew.real_agent import real_inputs, tables
from skew.record import CONNECTED, URL, HourlyWriter
from skew.referee import GRID, Result
from skew.referee import replay as referee
from skew.replay import Batch
from skew.windows import (
    AFTER,
    BEFORE,
    MAX_INFO_DELAY_US,
    NAMES,
    ORDER_DELAY_US,
    SEC,
    SECONDS,
    Quotes,
    Trades,
    _see,
    back_to_back,
    cut,
    midnight,
)

log = logging.getLogger("paper")
ROOT, LOCK = Path("data/paper"), Path("exams/final.json")
AGENT, USUAL = Path("agents/lean/final_11.pt"), 3
BONUS = rr.BAND_BONUSES[USUAL]
FORMULAS = ("rule", "glft")
MAKERS = ("agent", *FORMULAS)
SHARDS = 6
STALE_US = 2 * SEC  # pull quotes when nothing at all has arrived for so long
# The exchange allows 30 new connections a minute and the recorder needs some of them. Six shards
# make at most 12. Waiting costs little: 15 minutes of history are needed again anyway.
RETRY_S = 30.0
LOSS_LIMIT = 300.0  # dollars a coin and day, on paper
KEEP_US = (BEFORE + SECONDS + AFTER + 200) * SEC
OFF = np.array([0.0, 0.0, -50.0, 50.0, 50.0], np.float32)
NO_FUNDING = np.zeros((0, 2))  # ponytail: left out here and in `match`; the final test charges it


class Rows:
    """Numbers in order of arrival, old ones dropped now and then. Views handed out stay valid."""

    def __init__(self, width: int):
        self.data, self.n = np.empty((4096, width)), 0

    def add(self, row: tuple) -> None:
        if self.n == len(self.data):
            recent = self.data[self.data[:, 1] > row[1] - KEEP_US]
            bigger = np.empty((max(4096, 2 * len(recent)), self.data.shape[1]))
            bigger[: len(recent)] = recent
            self.data, self.n = bigger, len(recent)
        self.data[self.n] = row
        self.n += 1

    def columns(self) -> list[np.ndarray]:
        x = self.data[: self.n]
        return [x[:, 0].astype(np.int64), x[:, 1].astype(np.int64), *x[:, 2:].T]


class Tape:
    """One coin's messages, cleaned as they arrive by the rules `data` uses for a whole day."""

    def __init__(self):
        self.quotes, self.trades = Rows(6), Rows(5)
        self.last_quote = self.last_trade = 0
        self.known: set[int] = set()
        self.resent = True

    def quote(self, recv: int, d: dict) -> None:
        if None in d["bbo"]:
            return
        bid, bid_sz, ask, ask_sz = (float(s[k]) for s in d["bbo"] for k in ("px", "sz"))
        ts = d["time"] * 1000
        if min(bid, bid_sz, ask_sz) > 0 and bid < ask and ts >= self.last_quote:
            self.last_quote = ts
            self.quotes.add((ts, recv, bid, ask, bid_sz, ask_sz))

    def trade(self, recv: int, some: list[dict]) -> None:
        for t in some:
            px, sz, ts = float(t["px"]), float(t["sz"]), t["time"] * 1000
            if min(px, sz) <= 0 or self.resent or t["tid"] in self.known:
                continue
            if len(self.known) > 100_000:  # a repeat comes soon after the first or never
                self.known.clear()
            self.known.add(t["tid"])
            if ts >= self.last_trade:
                self.last_trade = ts
                self.trades.add((ts, recv, {"B": 1, "A": -1}[t["side"]], px, sz))
        self.resent = False

    def seen(self) -> tuple[Quotes, Trades]:
        return Quotes(*self.quotes.columns()), Trades(*self.trades.columns())

    def day(self, until: int = 0) -> Day:
        """All of it as `cut` wants it. A book silent before `until` has not changed: say so again."""
        q, t = self.seen()
        if q.ts[-1] < until:
            q = Quotes(*(np.append(x, x[-1]) for x in q))
            q.ts[-1], q.recv[-1] = until, max(until, q.recv[-1])
        names = ("ts", "recv", "bid_px", "ask_px", "bid_sz", "ask_sz")
        quotes = pl.DataFrame(dict(zip(names, q)))
        return Day(quotes, pl.DataFrame(dict(zip(("ts", "recv", "side", "px", "sz"), t))), {}, True, [])


class Mind:
    """The three makers. Answers one second at a time, for every inventory they could hold."""

    def __init__(self):
        self.agent = load(AGENT).requires_grad_(False)
        formulas = json.loads(rr.BANDS.read_text())["formulas"]
        self.formulas = {n: formulas[n][USUAL] for n in FORMULAS}

    def _formulas(self, seen: torch.Tensor, spread: torch.Tensor) -> list[torch.Tensor]:
        """[window, second, 13, 5] each. Formulas read `seen` and the spread, so the rest is blank."""
        blank = torch.zeros(seen.shape[:2])
        b = Batch(**{f.name: blank for f in fields(Batch)} | {"seen": seen, "spread_bps": spread})
        return [rr.banded_table(n, row, b) for n, row in self.formulas.items()]

    @torch.no_grad()
    def second(self, seen: np.ndarray, spread: np.ndarray, state):
        """`seen` is [coin, NAMES]. Returns [coin, maker, 13, 5] and the agent's memory."""
        x = torch.from_numpy(seen)[:, None]
        read = real_inputs(SimpleNamespace(seen=x), torch.full((len(x),), BONUS))[:, 0]
        ours, state, _ = self.agent(read, state)
        others = [t[:, 0] for t in self._formulas(x, torch.from_numpy(spread))]
        return torch.stack([ours, *others], 1).float().numpy(), state

    @torch.no_grad()
    def whole(self, seen: np.ndarray) -> np.ndarray:
        """The same for one finished window, as the replay does it: [maker, second, 13, 5]."""
        x = torch.from_numpy(seen)[None]
        ours = tables(self.agent, real_inputs(SimpleNamespace(seen=x), torch.tensor([BONUS])))
        spread = x[:, 0, NAMES.index("spread_bps")]
        return torch.cat([ours, *self._formulas(x, spread)]).float().numpy()


class Running:
    """A window being traded, for the coins with enough history."""

    def __init__(self, start: int, coins: list[str], delays: list[int]):
        self.start, self.coins, self.delays, self.state = start, coins, delays, None
        n = len(coins)
        self.seen = np.zeros((n, SECONDS, len(NAMES)), np.float32)
        self.tables = np.broadcast_to(OFF, (n, len(MAKERS), SECONDS, 13, 5)).copy()
        self.pulled = np.ones((n, len(MAKERS), SECONDS), bool)  # until a second is answered
        self.late = np.full(SECONDS, np.nan)  # milliseconds from the decision's time to its answer


def _day(us: int) -> date:
    return datetime.fromtimestamp(us / SEC, UTC).date()


def _delay(q: Quotes) -> int:
    return int(np.clip(np.median(q.recv - q.ts), 0, MAX_INFO_DELAY_US))


class Trader:
    """Everything but the network and the clock, so that tests can drive it with old recordings."""

    def __init__(self, coins: list[str], root: Path = ROOT, name: str = "0"):
        self.coins, self.root, self.name = coins, root, name
        self.train = set(_config("coins")["train"])
        self.tapes = {c: Tape() for c in ("BTC", *coins)}
        self.mind, self.writer = Mind(), HourlyWriter(root / f"shard-{name}/data/live")
        self.since: int | None = None  # when unbroken data began
        self.heard = 0
        self.running: Running | None = None
        self.unsaved: list[Running] = []
        self.ended: list[Running] = []  # waiting for what happens after them
        self.unscored: list[tuple[Running, int]] = []
        self.lost = self._lost_before()  # (day, coin, maker): dollars

    def _lost_before(self) -> dict[tuple[str, str, str], float]:
        """Losses already on file, so that a restart does not lift the daily limit."""
        path, lost = self.root / f"results-{self.name}.jsonl", {}
        for r in map(json.loads, path.read_text().splitlines() if path.exists() else []):
            key = str(_day(r["start"])), r["coin"], r["maker"]
            lost[key] = lost.get(key, 0.0) + r.get("lost", 0.0)
        return lost

    # --- messages ---

    def connected(self, recv_ns: int) -> None:
        """After a break nothing is quoted until there is enough unbroken history again. Windows still
        waiting for what comes after them have no result; those whose data is complete keep theirs."""
        self.since, self.running, self.ended = None, None, []
        for t in self.tapes.values():
            t.resent = True
        self.writer.write(recv_ns, CONNECTED)

    def message(self, recv_ns: int, raw: str) -> None:
        msg = json.loads(raw)
        if msg["channel"] not in ("bbo", "trades") or not msg["data"]:
            return
        quote, data = msg["channel"] == "bbo", msg["data"]
        coin, recv = data["coin"] if quote else data[0]["coin"], recv_ns // 1000
        (self.tapes[coin].quote if quote else self.tapes[coin].trade)(recv, data)
        self.since, self.heard = self.since or recv, recv
        if coin == "BTC" or coin in self.train:  # the recorder keeps the others
            self.writer.write(recv_ns, raw)

    # --- one second ---

    def begin(self, now: int) -> None:
        """Start a window if one starts now and there is enough history."""
        first = midnight(_day(now))
        if now not in back_to_back(first, first + DAY_US) or self.since is None:
            return
        enough = lambda c: (r := self.tapes[c].quotes).n and r.data[0, 1] <= now - BEFORE * SEC
        if self.since > now - BEFORE * SEC or not enough("BTC"):
            return
        coins = [c for c in self.coins if enough(c) and self.tapes[c].trades.n]
        if coins:
            delays = [_delay(self.tapes[c].seen()[0]) for c in coins]
            self.running = Running(now, coins, delays)

    def snapshot(self, now: int):
        """What `decide` needs, taken before any later message can arrive."""
        if self.running is None:
            self.begin(now)
        r = self.running
        if r is None:
            return None
        n = (now - r.start) // SEC
        if n >= SECONDS:
            self.ended.append(r)
            self.unsaved.append(r)
            self.running = None
            return self.snapshot(now)
        fresh = now - self.heard <= STALE_US
        return r, n, fresh, self.tapes["BTC"].seen()[0], [self.tapes[c].seen() for c in r.coins]

    def decide(self, shot) -> None:
        r, n, fresh, btc, tapes = shot
        at = NAMES.index("info_delay")
        for k, (q, t) in enumerate(tapes):
            r.seen[k, n] = _see(q, t, btc, np.array([r.start]))[0][0, n]
            r.seen[k, n, at] = r.delays[k] / SEC
        spread = r.seen[:, 0, NAMES.index("spread_bps")].copy()
        answers, r.state = self.mind.second(r.seen[:, n], spread, r.state)
        day = str(_day(r.start))
        for k, c in enumerate(r.coins):
            for m, maker in enumerate(MAKERS):
                if fresh and self.lost.get((day, c, maker), 0.0) < LOSS_LIMIT:
                    r.tables[k, m, n], r.pulled[k, m, n] = answers[k, m], False
        r.late[n] = time.time() * 1000 - (r.start / 1000 + n * 1000)

    # --- finished windows ---

    def due(self, now: int):
        """The next small job, with its data taken before any later message can arrive: one finished
        window to save, or one training coin for the referee. Small, so that no decision waits."""
        if self.unsaved:
            return self._save, (self.unsaved.pop(0),)
        end = (SECONDS + AFTER) * SEC
        for r in self.ended:
            waiting = [c for c in ("BTC", *r.coins) if self.tapes[c].last_quote < r.start + end]
            if now > r.start + end and (not waiting or now > r.start + end + 100 * SEC):
                self.ended.remove(r)
                self.unscored += [(r, k) for k, c in enumerate(r.coins) if c in self.train]
                break
        if not self.unscored:
            return None
        r, k = self.unscored.pop(0)
        own, btc = (self.tapes[c].day(r.start + end) for c in (r.coins[k], "BTC"))
        return self._score, (r, k, own, btc)

    def _save(self, r: Running) -> None:
        folder = self.root / "decisions" / str(_day(r.start))
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / f"{r.start}-{self.name}.npz",
            coins=np.array(r.coins),
            delays=np.array(r.delays),
            seen=r.seen,
            agent=r.tables[:, 0],
            pulled=r.pulled,
            late=r.late,
        )

    def _score(self, r: Running, k: int, own: Day, btc: Day) -> None:
        coin = r.coins[k]
        found = cut(coin, own, btc, [r.start], NO_FUNDING)
        if not found:
            log.warning("no result for %s at %s", coin, r.start)
            return
        w = replace(found[0], fill_delay=r.delays[k])
        for m, maker in enumerate(MAKERS):
            out = referee(w, r.tables[k, m].astype(float))
            price = out.dollars / max(out.fills + out.hedges, 1)
            key = str(_day(r.start)), coin, maker
            lost = (out.closing - out.profit) * price / 1e4
            self.lost[key] = self.lost.get(key, 0.0) + lost
            row = {"start": r.start, "coin": coin, "maker": maker, "lost": round(lost, 6)} | _short(out)
            with open(self.root / f"results-{self.name}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")


def _short(r: Result) -> dict:
    kept = ("fills", "hedges", "requests", "profit", "closing", "end_inventory", "most_held")
    return {n: round(float(getattr(r, n)), 6) for n in kept}


def _alive(path: Path, now: dict) -> None:
    fresh = path.with_suffix(".part")
    fresh.write_text(json.dumps(now))
    os.replace(fresh, path)  # whoever reads it sees the old file or the new one, never half


# --- the network ---


async def _listen(trader: Trader, url: str, retry_s: float = RETRY_S) -> None:
    while True:
        try:
            async with connect(url, max_size=2**24) as ws:
                trader.connected(time.time_ns())
                for coin in trader.tapes:
                    for feed in ("bbo", "trades"):
                        ask = {"method": "subscribe", "subscription": {"type": feed, "coin": coin}}
                        await ws.send(json.dumps(ask))
                while True:  # Bitcoin alone is never silent for so long
                    raw = await asyncio.wait_for(ws.recv(), 10)
                    trader.message(time.time_ns(), raw)
        except Exception as e:  # noqa: BLE001 whatever it was, connect again: nothing is quoted meanwhile
            log.warning("shard %s reconnecting: %r", trader.name, e)
            trader.since = trader.running = None
        await asyncio.sleep(retry_s)


async def _tick(trader: Trader) -> None:
    now = (time.time_ns() // 1000 // SEC + 1) * SEC
    while True:
        await asyncio.sleep(max(0.0, now / SEC - time.time()) + 0.001)
        if (shot := trader.snapshot(now)) is not None:
            await asyncio.to_thread(trader.decide, shot)
        if (job := trader.due(now)) is not None:
            await asyncio.to_thread(job[0], *job[1])
        alive = {"now": now, "trading": trader.running.coins if trader.running else []}
        _alive(trader.root / f"alive-{trader.name}.json", alive)
        # after a stall the missed seconds stay unanswered, so nothing is quoted in them
        now = max(now + SEC, (time.time_ns() // 1000 // SEC) * SEC)


def _shard(name: str, coins: list[str], root: Path, url: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent stops us

    async def both() -> None:
        trader = Trader(coins, root, name)
        await asyncio.gather(_listen(trader, url), _tick(trader))

    asyncio.run(both())


def run(root: Path = ROOT, url: str = URL) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / ".lock", "w")  # noqa: SIM115 held until we stop
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # two traders would save everything twice
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())  # leaving takes the shards along
    coins = [*rr.recorded_coins(), *json.loads(LOCK.read_text())["coins"]]
    start = lambda k: multiprocessing.Process(
        target=_shard, args=(str(k), coins[k::SHARDS], root, url), daemon=True
    )
    shards = {k: start(k) for k in range(SHARDS)}
    for p in shards.values():
        p.start()
    while True:
        time.sleep(5)
        for k, p in shards.items():
            if not p.is_alive():
                log.error("shard %s stopped with %s, starting it again", k, p.exitcode)
                shards[k] = start(k)
                shards[k].start()


# --- looking at it ---


def status(root: Path = ROOT) -> dict:
    now, alive = time.time(), {}
    for p in sorted(root.glob("alive-*.json")):
        x = json.loads(p.read_text())
        alive[p.stem] = f"{now - x['now'] / SEC:.0f} s ago, {len(x['trading'])} coins trading"
    saved = sorted(root.glob("decisions/*/*.npz"))
    late = [np.load(p)["late"] for p in saved[-60:]]
    late = np.concatenate(late or [np.zeros(0)])
    rows = [json.loads(x) for p in root.glob("results-*.jsonl") for x in p.read_text().splitlines()]
    out = {"alive": alive, "windows saved": len(saved)}
    if len(late):
        answered = late[~np.isnan(late)]
        out["answered"] = round(len(answered) / len(late), 4)
        out["in time"] = round(float((answered <= ORDER_DELAY_US / 1000).mean()), 4)
        out["typical answer, ms"] = round(float(np.median(answered)), 1)
    for m in MAKERS:
        some = [r for r in rows if r["maker"] == m]
        if fills := sum(r["fills"] for r in some):
            paid = sum(r["closing"] - r["profit"] for r in some) / fills
            out[f"training coins, {m}"] = f"{fills:.0f} fills, {paid:.2f} bps lost a fill"
    return out


def _choices(table: np.ndarray, start: int) -> np.ndarray:
    """What the referee would do at each second and inventory: distances, hedge, and sides off."""
    luck = np.random.default_rng([0, start % 2**32]).random((SECONDS, 5))[:, None]
    chance = 1 / (1 + np.exp(-np.clip(table[..., 2:], -60, 60)))
    d = np.clip(table[..., :2], GRID[0], GRID[-1])
    j = np.minimum(np.searchsorted(GRID, d, side="right"), len(GRID) - 1)
    share = (d - GRID[j - 1]) / (GRID[j] - GRID[j - 1])
    return np.concatenate([np.where(luck[..., 3:] < share, j, j - 1), luck[..., :3] < chance], -1)


def _match_coin(job: tuple[str, date, Path]) -> list[tuple[int, int, float, float]]:
    """(decisions, identical ones, live profit, replayed profit) for each window of one coin.
    No numbers for a window that cannot be replayed: the day's first needs the evening before."""
    torch.set_num_threads(1)
    coin, day, root = job
    mind, out = Mind(), []
    lines = [x for p in root.glob("results-*.jsonl") for x in p.read_text().splitlines()]
    live = {
        r["start"]: r["profit"] for r in map(json.loads, lines) if (r["coin"], r["maker"]) == (coin, "agent")
    }
    whole = None
    for path in sorted((root / "decisions" / str(day)).glob("*.npz")):
        z, start = np.load(path), int(path.stem.split("-")[0])
        if coin not in z["coins"] or start not in live:
            continue
        k = z["coins"].tolist().index(coin)
        if whole is None:
            shard = root / f"shard-{path.stem.split('-')[1]}"
            # no gaps: a broken window was never saved, and the silence before it started is not one
            whole = [replace(load_day(c, day, "live", root=shard), gaps=[]) for c in (coin, "BTC")]
        found = cut(coin, *whole, [start], NO_FUNDING)
        if not found:
            out.append((0, 0, np.nan, np.nan))
            continue
        w, asked = replace(found[0], fill_delay=int(z["delays"][k])), ~z["pulled"][k, 0]
        w.seen[:, NAMES.index("info_delay")] = z["delays"][k] / SEC
        table = mind.whole(w.seen)[0]
        same = (_choices(table, start) == _choices(z["agent"][k], start)).all((1, 2))
        table = np.where(asked[:, None, None], table, OFF)
        again = referee(w, table.astype(float)).profit
        out.append((int(asked.sum()), int((same & asked).sum()), live[start], again))
    return out


def match(day: date, root: Path = ROOT, workers: int = 4) -> dict:
    """Over all training coins: the design asks for 99% identical decisions and profit within 2%."""
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_match_coin, [(c, day, root) for c in rr.recorded_coins()]))
    rows = np.array([r for p in parts for r in p], float).reshape(-1, 4)
    lost = np.isnan(rows[:, 2])
    asked, same, live, again = rows[~lost].sum(0)
    out = {
        "windows": int((~lost).sum()),
        "not replayable": int(lost.sum()),
        "decisions": int(asked),
        "identical": same / max(asked, 1),
    }
    out |= {"live profit, bps": live, "replayed profit, bps": again, "difference": abs(live / again - 1)}
    return out | {"passed": bool(out["identical"] >= 0.99 and out["difference"] <= 0.02)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    match_day = match
    match sys.argv[1:]:
        case ["run"]:
            run()
        case ["status"]:
            print(json.dumps(status(), indent=1))
        case ["match", day]:
            print(json.dumps(match_day(date.fromisoformat(day)), indent=1))
        case _:
            sys.exit(__doc__)
