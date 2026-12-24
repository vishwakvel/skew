import asyncio
import json

import pytest
from websockets.asyncio.server import serve

from skew.record import (
    ContextThrottle,
    FeedRefused,
    HourlyWriter,
    health,
    read_gaps,
    read_lines,
    record,
)

HOUR = 3_600_000_000_000
T0 = 1798135200_000000000  # 2026-12-24 18:00 UTC
BBO = '{"channel":"bbo","data":{"coin":"ADA","time":1,"bbo":[{"px":"1","sz":"1","n":1},null]}}'
CONNECTED = '{"channel":"connected"}'
TRADES = '{"channel":"trades","data":[]}'


# --- files ---


def test_new_hour_new_file(tmp_path):
    w = HourlyWriter(tmp_path)
    w.write(T0 + 1, "a")
    w.write(T0 + HOUR, "b")
    w.close()
    assert sorted(p.name for p in tmp_path.rglob("*.gz")) == [
        f"18-{T0 + 1}.jsonl.gz",
        f"19-{T0 + HOUR}.jsonl.gz",
    ]
    assert list(read_lines(tmp_path / "2026-12-24")) == [f"{T0 + 1} a", f"{T0 + HOUR} b"]


def test_restart_in_the_same_hour_keeps_both(tmp_path):
    for i in (1, 2):
        w = HourlyWriter(tmp_path)
        w.write(T0 + i, str(i))
        w.close()
    assert len(list(read_lines(tmp_path / "2026-12-24"))) == 2


def test_cut_off_file_is_readable(tmp_path):
    w = HourlyWriter(tmp_path)
    for i in range(1000):
        w.write(T0 + i, "x" * 50)
    w.close()
    f = next(tmp_path.rglob("*.gz"))
    f.write_bytes(f.read_bytes()[:-20])
    f.rename(f.with_name(f.name + ".part"))
    lines = list(read_lines(tmp_path / "2026-12-24"))
    assert lines and all(len(s.split(" ", 1)[1]) == 50 for s in lines)


def test_flushes_every_5_seconds(tmp_path):
    now = [T0]
    w = HourlyWriter(tmp_path, clock=lambda: now[0])
    w.write(T0, "a")
    now[0] += 5_000_000_000
    w.write(T0 + 1, "b")
    assert f"{T0} a" in list(read_lines(tmp_path / "2026-12-24"))
    w.close()


def test_context_throttle():
    t = ContextThrottle()
    s = 1_000_000_000
    assert t.keep("ADA", T0)
    assert not t.keep("ADA", T0 + 59 * s)
    assert t.keep("BTC", T0 + 59 * s)
    assert t.keep("ADA", T0 + 60 * s)


# --- connection, against a local fake exchange ---


def run_against(tmp_path, script, seconds=1.0, skip=(), skip_from=1, **kw):
    """Run the recorder against `script(ws, n)`, called once per connection after subscriptions."""
    connections = []

    async def handler(ws):
        connections.append(1)
        n = len(connections)
        for _ in range(3):
            sub = json.loads(await ws.recv())["subscription"]
            if sub["type"] not in skip or n < skip_from:
                reply = {"method": "subscribe", "subscription": sub}
                await ws.send(json.dumps({"channel": "subscriptionResponse", "data": reply}))
        await script(ws, n)

    async def main():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            stop = asyncio.Event()
            asyncio.get_running_loop().call_later(seconds, stop.set)
            kw.setdefault("free_gb", lambda: 100)
            await record(["ADA"], tmp_path, url=f"ws://127.0.0.1:{port}", stop=stop, retry_s=0.05, **kw)

    asyncio.run(main())
    saved = [x.split(" ", 1)[1] for d in sorted(tmp_path.glob("2*")) for x in read_lines(d)]
    saved = [x for x in saved if x != CONNECTED]
    return saved, read_gaps(tmp_path), len(connections)


def test_records_market_messages(tmp_path):
    async def script(ws, n):
        for m in (BBO, TRADES, BBO):
            await ws.send(m)
        await ws.wait_closed()

    saved, gaps, _ = run_against(tmp_path, script, 0.5)
    assert saved == [BBO, TRADES, BBO]
    assert [g["why"] for g in gaps] == ["start"]
    assert not list(tmp_path.rglob("*.part"))


def test_disconnect_logs_a_gap_and_resumes(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        if n > 1:
            await ws.wait_closed()

    saved, gaps, n = run_against(tmp_path, script)
    assert n == 2 and saved == [BBO, BBO]
    assert [g["why"] for g in gaps] == ["start", "disconnect"]
    assert gaps[1]["end"] > gaps[1]["start"]


def test_silence_logs_a_gap(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        while n == 1:
            await ws.send('{"channel":"pong"}')
            await asyncio.sleep(0.05)
        await ws.wait_closed()

    saved, gaps, n = run_against(tmp_path, script, 0.8, silence_s=0.3)
    assert n >= 2
    assert [g["why"] for g in gaps][:2] == ["start", "silence"]
    assert gaps[1]["end"] - gaps[1]["start"] >= 300_000


def test_pause_without_reconnect_is_still_a_gap(tmp_path, monkeypatch):
    """After a laptop sleep the socket can carry on as if nothing happened."""
    now = [T0]
    monkeypatch.setattr("skew.record.time.time_ns", lambda: now[0])

    async def script(ws, n):
        await ws.send(BBO)
        await asyncio.sleep(0.2)
        now[0] += 60_000_000_000
        await ws.send(BBO)
        await ws.wait_closed()

    _, gaps, _ = run_against(tmp_path, script, 0.6)
    assert [(g["why"], g["end"] - g["start"]) for g in gaps[1:]] == [("silence", 60_000_000)]


def test_restart_gap_begins_at_last_saved_message(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        await ws.wait_closed()

    run_against(tmp_path, script, 0.3)
    last = [x for x in read_lines(next(tmp_path.glob("2*"))) if BBO in x][-1].split()[0]
    _, gaps, _ = run_against(tmp_path, script, 0.3)
    assert gaps[-1]["why"] == "start" and gaps[-1]["start"] == int(last) // 1000


def test_missing_confirmation_stops(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        await ws.wait_closed()

    with pytest.raises(FeedRefused, match="ADA"):
        run_against(tmp_path, script, 3, skip=("bbo",), confirm_s=0.2)


def test_everything_refused_stops_even_though_silence_comes_first(tmp_path):
    async def script(ws, n):
        await ws.wait_closed()

    refused = ("bbo", "trades", "activeAssetCtx")
    with pytest.raises(FeedRefused):  # silence : confirm is 1 : 3, as in real use
        run_against(tmp_path, script, 3, skip=refused, silence_s=0.1, confirm_s=0.3)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        '{"no":"channel"}',
        "[1]",
        '{"channel":"activeAssetCtx","data":{}}',
        '{"channel":"subscriptionResponse","data":{}}',
    ],
)
def test_odd_messages_are_kept_and_recording_goes_on(tmp_path, bad):
    async def script(ws, n):
        await ws.send(bad)
        await ws.send(BBO)
        await ws.wait_closed()

    saved, _, n = run_against(tmp_path, script, 0.4)
    assert n == 1 and saved[-1] == BBO
    assert json.loads(saved[0]) == {"channel": "unreadable", "raw": bad}


def test_file_error_does_not_end_recording(tmp_path, monkeypatch):
    real, failed = HourlyWriter.write, []

    def flaky(self, recv_ns, raw):
        if raw == BBO and not failed:
            failed.append(1)
            raise OSError("disk hiccup")
        real(self, recv_ns, raw)

    monkeypatch.setattr(HourlyWriter, "write", flaky)

    async def script(ws, n):
        await ws.send(BBO)
        await ws.wait_closed()

    saved, gaps, n = run_against(tmp_path, script, 0.6)
    assert n == 2 and saved == [BBO] and gaps[-1]["why"] == "error"


def test_feed_lost_on_reconnect_is_retried_and_logged(tmp_path):
    asked = []

    async def script(ws, n):
        await ws.send(BBO)
        if n == 1:
            return
        sub = json.loads(await ws.recv())["subscription"]  # the recorder asks again
        asked.append(sub)
        reply = {"method": "subscribe", "subscription": sub}
        await ws.send(json.dumps({"channel": "subscriptionResponse", "data": reply}))
        await ws.wait_closed()

    _, gaps, _ = run_against(tmp_path, script, 2.0, skip=("trades",), skip_from=2, confirm_s=0.2)
    assert asked == [{"type": "trades", "coin": "ADA"}]
    lost = [g for g in gaps if g.get("coin")]
    assert [(g["coin"], g["why"]) for g in lost] == [("ADA", "trades refused")]
    assert lost[0]["end"] > lost[0]["start"]


def test_connections_are_marked_and_waits_grow(tmp_path):
    async def script(ws, n):
        return

    _, _, n = run_against(tmp_path, script, 1.0)
    marks = [x for d in tmp_path.glob("2*") for x in read_lines(d) if CONNECTED in x]
    assert len(marks) == n
    assert n <= 5  # waits of 0.05, 0.1, 0.2, 0.4: a steady 0.05 would give about 20


def test_ping_is_sent(tmp_path):
    got = []

    async def script(ws, n):
        await ws.send(BBO)
        got.append(await ws.recv())
        await ws.wait_closed()

    run_against(tmp_path, script, 0.6, ping_s=0.1, silence_s=0.4)
    assert json.loads(got[0]) == {"method": "ping"}


def test_clock_stepping_back_does_not_hide_silence(tmp_path, monkeypatch):
    now = [T0]
    monkeypatch.setattr("skew.record.time.time_ns", lambda: now[0])

    async def script(ws, n):
        await ws.send(BBO)
        await asyncio.sleep(0.1)
        now[0] -= HOUR
        await ws.wait_closed()

    _, _, n = run_against(tmp_path, script, 1.0, silence_s=0.2)
    assert n >= 2


def test_damaged_file_and_gap_row_do_not_block_a_restart(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        await ws.wait_closed()

    run_against(tmp_path, script, 0.3)
    day = next(tmp_path.glob("2*"))
    (day / "23-9999999999999999999.jsonl.gz.part").write_bytes(bytes(100))
    with open(tmp_path / "gaps.jsonl", "a") as f:
        f.write('{"start": 1, "en')
    saved, gaps, _ = run_against(tmp_path, script, 0.3)
    assert saved == [BBO, BBO] and len(gaps) == 2


def test_low_disk_stops_cleanly(tmp_path):
    async def script(ws, n):
        while True:
            await ws.send(BBO)
            await asyncio.sleep(0.02)

    readings = iter([100])
    run_against(tmp_path, script, 5, free_gb=lambda: next(readings, 9), disk_s=0.1)
    assert list(tmp_path.rglob("*.gz")) and not list(tmp_path.rglob("*.part"))


def test_second_recorder_is_refused(tmp_path):
    async def script(ws, n):
        await ws.send(BBO)
        with pytest.raises(BlockingIOError):
            await record(["ADA"], tmp_path, url="ws://127.0.0.1:1")
        await ws.wait_closed()

    saved, _, _ = run_against(tmp_path, script, 0.4)
    assert saved == [BBO]


# --- health check ---

S = 1_000_000_000


def quote(coin, recv_ns, lag_ms):
    ts = recv_ns // 1_000_000 - lag_ms
    side = '{"px":"98765.4","sz":"1","n":1}'
    return f'{{"channel":"bbo","data":{{"coin":"{coin}","time":{ts},"bbo":[{side},{side}]}}}}'


def make_recording(root):
    w = HourlyWriter(root)
    for coin, at, lag in [("SOL", 0, 300), ("ADA", 1, 400), ("ADA", 21, 500), ("ADA", 22, -10)]:
        w.write(T0 + at * S, quote(coin, T0 + at * S, lag))
    w.close()
    gap = {"start": T0 // 1000 + 1_000_000, "end": T0 // 1000 + 21_000_000, "why": "silence"}
    (root / "gaps.jsonl").write_text(json.dumps(gap) + "\n")


def test_health_counts(tmp_path):
    make_recording(tmp_path)
    h = health(tmp_path, T0 // 1000, T0 // 1000 + 25_000_000)
    assert h["messages"] == {"ADA": 3, "SOL": 1}
    assert h["gaps"] == 1 and h["gap_seconds"] == 20
    assert h["lag_ms_p50"] == 350 and h["negative_lag_share"] == 0.25
    assert h["silent_minutes"] == {"ADA": 0.1, "SOL": 0.4}
    assert "98765" not in json.dumps(h)  # counts only, never prices


def test_health_ignores_context_and_reports_late_quotes(tmp_path):
    w = HourlyWriter(tmp_path)
    w.write(T0, '{"channel":"connected"}')
    w.write(T0, '{"channel":"activeAssetCtx","data":{"coin":"DOT","ctx":{}}}')
    w.write(T0, TRADES)
    w.write(T0 + S, quote("ADA", T0 + S, 7000))
    w.write(T0 + S, quote("ADA", T0 + S, 100))
    w.close()
    h = health(tmp_path, T0 // 1000, T0 // 1000 + 2_000_000)
    assert h["messages"] == {"ADA": 2}
    assert h["lag_ms_p50"] == 100 and h["late_share"] == 0.5


def test_health_counts_only_the_window(tmp_path):
    make_recording(tmp_path)
    h = health(tmp_path, T0 // 1000 + 11_000_000, T0 // 1000 + 21_500_000)
    assert h["messages"] == {"ADA": 1} and h["gap_seconds"] == 10


def test_health_notices_a_dead_recorder(tmp_path):
    make_recording(tmp_path)
    h = health(tmp_path, T0 // 1000, T0 // 1000 + 122_000_000)
    assert h["gaps"] == 2 and h["gap_seconds"] == 120  # 20 logged, then 100 of nothing
