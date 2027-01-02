import asyncio
import gzip
import json
import time
from datetime import date

import numpy as np
import pytest
from websockets.asyncio.server import serve

from skew import paper
from skew.data import load_day
from skew.windows import BEFORE, NAMES, SEC, back_to_back, midnight

DAY = date(2027, 1, 1)
STARTS = back_to_back(midnight(DAY), midnight(DAY) + 86_400 * SEC)
START = int(STARTS[1])  # the first window needs data from the evening before


def feed(coins, seconds, seed=0):
    """Made-up messages: (recv_ns, raw), with crossed books, late and repeated trades mixed in."""
    rng, out, tid = np.random.default_rng(seed), [], 0
    begin = START - (BEFORE + 20) * SEC
    for coin in coins:
        mid, px = 100.0, lambda x: f"{x:.3f}"
        for k in range(2 * seconds):
            ts = begin + k * SEC // 2
            recv = ts + int(rng.integers(250_000, 450_000))
            mid += 0.01 * rng.integers(-1, 2)
            bad = k % 97 == 5
            sizes = [f"{x:.1f}" for x in rng.uniform(5, 50, 2)]
            sides = [
                {"px": px(mid + (0.05 if bad else -0.01)), "sz": sizes[0]},
                {"px": px(mid + 0.01), "sz": sizes[1]},
            ]
            stamp = (ts - (3 * SEC if k % 101 == 7 else 0)) // 1000
            data = {"coin": coin, "time": stamp, "bbo": sides if k % 211 else [None, sides[1]]}
            out.append((recv * 1000, json.dumps({"channel": "bbo", "data": data}, separators=(",", ":"))))
            if k % 3 == 0:
                buy = bool(rng.integers(2))
                t = {"coin": coin, "side": "B" if buy else "A", "px": px(mid + (0.03 if buy else -0.03))}
                t |= {"sz": "2.0", "time": ts // 1000, "tid": tid, "users": ["a", "b"]}
                tid += k % 5 != 0  # some are sent twice
                raw = json.dumps({"channel": "trades", "data": [t]}, separators=(",", ":"))
                out.append((recv * 1000 + 1, raw))
    return sorted(out)


def drive(trader, messages, until, before=lambda now: None):
    """Play messages and seconds in the order a live run would meet them."""
    now, k = (messages[0][0] // 1000 // SEC + 1) * SEC, 0
    trader.connected(messages[0][0] - 1)
    while now <= until:
        while k < len(messages) and messages[k][0] // 1000 <= now:
            trader.message(*messages[k])
            k += 1
        before(now)
        if (shot := trader.snapshot(now)) is not None:
            trader.decide(shot)
        while (job := trader.due(now)) is not None:
            job[0](*job[1])
        now += SEC


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    t = paper.Trader(["ADA", "SOL"], root)  # one training coin and one held out
    seconds = BEFORE + 20 + 400 + 305 + 20
    drive(t, feed(["BTC", "ADA", "SOL"], seconds), START + 715 * SEC)
    t.writer.close()
    return root, t


def test_messages_are_cleaned_as_for_a_whole_day(ran):
    root, t = ran
    for coin in ("ADA", "BTC"):
        day = load_day(coin, DAY, "live", root=root / "shard-0")
        live = t.tapes[coin].day()
        for name in ("quotes", "trades"):
            ours, theirs = getattr(live, name), getattr(day, name)
            assert len(ours) > 500
            for column in ours.columns:
                assert np.array_equal(ours[column].to_numpy(), theirs[column].to_numpy()), (coin, column)


def test_live_decisions_and_profit_equal_the_replay(ran):
    root, _ = ran
    rows = paper._match_coin(("ADA", DAY, root))
    assert len(rows) == 1
    asked, same, live, again = rows[0]
    assert asked == same == 400 and live == pytest.approx(again, abs=1e-6)
    made = [json.loads(x) for x in (root / "results-0.jsonl").read_text().splitlines()]
    assert {r["maker"] for r in made} == set(paper.MAKERS) and max(r["fills"] for r in made) > 5


def test_held_out_coins_leave_decisions_and_nothing_else(ran):
    root, t = ran
    saved = np.load(next(root.glob("decisions/*/*.npz")))
    assert saved["coins"].tolist() == ["ADA", "SOL"] and np.abs(saved["agent"][1]).sum() > 0
    results = "".join(p.read_text() for p in root.glob("results-*"))
    raw = b"".join(gzip.decompress(p.read_bytes()) for p in root.glob("shard-0/data/live/*/*")).decode()
    assert "ADA" in results and "SOL" not in results and "SOL" not in raw
    assert not any("SOL" in key for key in t.lost)


def test_quotes_are_pulled_when_the_feed_goes_quiet_or_the_day_loses_too_much(tmp_path):
    t = paper.Trader(["ADA"], tmp_path)
    messages = [m for m in feed(["BTC", "ADA"], BEFORE + 120) if not 5 <= (m[0] / 1000 - START) / SEC < 12]

    def before(now):
        if now == START + 30 * SEC:
            t.lost[str(DAY), "ADA", "rule"] = paper.LOSS_LIMIT

    drive(t, messages, START + 40 * SEC, before)
    pulled = t.running.pulled[0]
    assert not pulled[:, :6].any() and pulled[:, 8:12].all() and not pulled[:, 14:30].any()
    assert (t.running.tables[0, 0, 9] == paper.OFF).all()
    assert pulled[1, 30:41].all() and not pulled[[0, 2], 30:41].any()  # only the maker that lost


def test_nothing_is_quoted_after_a_break_until_there_is_history(tmp_path):
    t = paper.Trader(["ADA"], tmp_path)
    drive(t, feed(["BTC", "ADA"], BEFORE + 60), START + 10 * SEC)
    assert t.running is not None
    t.connected((START + 11 * SEC) * 1000)
    assert t.running is None and t.snapshot(START + 12 * SEC) is None
    t.since = START + 12 * SEC
    assert t.snapshot(START + 400 * SEC) is None and t.running is None


def test_match_notices_a_changed_decision(ran, tmp_path):
    root, _ = ran
    table = np.load(next(root.glob("decisions/*/*.npz")))["agent"][0].astype(float)
    other = table.copy()
    other[7, :, 0] += 3  # one second, a much wider ask
    same = (paper._choices(table, START) == paper._choices(other, START)).all((1, 2))
    assert not same[7] and same.sum() == 399


def test_inputs_are_named_as_the_replay_expects():
    assert NAMES.index("info_delay") == len(NAMES) - 1


def test_it_reconnects_slowly_and_forgets_its_history(tmp_path):
    t, opened = paper.Trader(["ADA"], tmp_path), []
    message = next(raw for _, raw in feed(["BTC"], 5) if '"bbo"' in raw and "null" not in raw)

    async def server(ws):
        opened.append(t.since)
        for _ in range(4):  # bbo and trades for two coins
            await ws.recv()
        await ws.send(message)
        await ws.send("not json")  # breaks the connection

    async def go():
        async with serve(server, "127.0.0.1", 0) as s:
            url = f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(paper._listen(t, url, retry_s=0.3), 1.0)

    asyncio.run(go())
    assert 2 <= len(opened) <= 4 and opened == [None] * len(opened)
    assert t.tapes["BTC"].quotes.n >= 1 and t.running is None
    assert 60 / paper.RETRY_S * paper.SHARDS <= 15  # half of what the exchange allows


def test_a_message_is_stamped_when_it_arrives_not_when_waiting_began(tmp_path):
    t, sent = paper.Trader(["ADA"], tmp_path), []
    message = next(raw for _, raw in feed(["BTC"], 5) if '"bbo"' in raw and "null" not in raw)

    async def server(ws):
        for _ in range(4):
            await ws.recv()
        await asyncio.sleep(0.5)
        sent.append(time.time_ns())
        await ws.send(message)
        await ws.wait_closed()

    async def go():
        async with serve(server, "127.0.0.1", 0) as s:
            url = f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(paper._listen(t, url), 1.0)

    asyncio.run(go())
    assert t.heard >= sent[0] // 1000


def test_a_quiet_coin_still_gets_its_result(tmp_path):
    t, end = paper.Trader(["ADA"], tmp_path), START + 705 * SEC
    messages = feed(["BTC", "ADA"], BEFORE + 20 + 850)
    quiet = [m for m in messages if '"ADA"' not in m[1] or m[0] // 1000 < end - 30 * SEC]
    drive(t, quiet, end + 102 * SEC)
    rows = [json.loads(x) for x in (tmp_path / "results-0.jsonl").read_text().splitlines()]
    assert [r["start"] for r in rows] == [START] * 3


def test_a_break_after_a_window_keeps_what_was_finished(tmp_path):
    t = paper.Trader(["ADA"], tmp_path)
    drive(t, feed(["BTC", "ADA"], BEFORE + 20 + 420), START + 401 * SEC)
    t.connected((START + 402 * SEC) * 1000)
    assert len(list(tmp_path.glob("decisions/*/*.npz"))) == 1
    r = paper.Running(START, ["ADA"], [0])
    t.unscored = [(r, 0)]  # its data is already complete
    t.connected((START + 720 * SEC) * 1000)
    assert t.unscored == [(r, 0)]


def test_the_days_losses_survive_a_restart(ran):
    root, t = ran
    again = paper.Trader(["ADA", "SOL"], root)
    assert t.lost and again.lost == pytest.approx(t.lost, abs=1e-5)


def test_the_alive_file_is_never_half_written(tmp_path, monkeypatch):
    path = tmp_path / "alive-0.json"
    paper._alive(path, {"now": 1, "trading": []})
    monkeypatch.setattr(paper.os, "replace", lambda a, b: None)  # stopped just before the swap
    paper._alive(path, {"now": 2, "trading": []})
    assert json.loads(path.read_text())["now"] == 1
    assert [p.name for p in tmp_path.glob("alive-*.json")] == ["alive-0.json"]
