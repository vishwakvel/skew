import gzip
import json
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from skew import final as f
from skew import rehearsal as h
from skew.data import check_access
from tests.test_rehearsal import FORMULAS, scores

FACTS = {"decimals": {"SOL": 2}, "taker": "0.00045", "maker": "0.00015"}


@pytest.mark.parametrize(
    "seeds, low, name",
    [
        ([0.01, 0.02], 0.001, "Wins"),
        ([-0.01, 0.02], 0.001, "Matches"),  # one seed behind
        ([0.01, 0.02], -0.049, "Matches"),
        ([-0.03, -0.01], -0.049, "Matches"),
        ([0.01, 0.02], -0.05, "Behind"),
        ([0.01, 0.02], float("nan"), "Behind"),
    ],
)
def test_outcome(seeds, low, name):
    assert f.outcome(seeds, [low, 0.2]) == name


def test_activity_counts_new_trades_and_reads_no_price(tmp_path):
    day = tmp_path / "data/live/2026-12-25"
    day.mkdir(parents=True)
    trade = (
        '{"channel":"trades","data":[{"coin":"SOL","px":"bad","tid":1},{"coin":"SOL","px":"bad","tid":2}]}'
    )
    book = '{"channel":"bbo","data":{"coin":"SOL","time":%d,"bbo":"bad"}}'
    lines = ['{"channel":"connected"}', trade, trade, *(book % t for t in (0, 1000, 3000, 7000)), trade]
    (day / "00-1.jsonl.gz").write_bytes(
        gzip.compress("".join(f"{k} {x}\n" for k, x in enumerate(lines)).encode())
    )
    got = f.activity(["SOL", "LTC"], [date(2026, 12, 25)], tmp_path)
    assert got == {"SOL": [4.0, 2.0], "LTC": [0.0, None]}  # the resent trades after connecting do not count
    log = (tmp_path / "exams/opened.jsonl").read_text().splitlines()
    assert len(log) == 2 and "counts" in log[0].lower()


def test_active_coins():
    seen = {"A": [3000.0, 5.0], "B": [2999.0, 0.1], "C": [9000.0, 5.1], "D": [9000.0, None], "E": [4000, 1]}
    assert f.active(seen) == ["A", "E"]


class NewYearsEve(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 31, 12, tzinfo=UTC)


@pytest.fixture
def locked(monkeypatch, tmp_path):
    """A locked test of two days on one coin, in a made-up project."""
    monkeypatch.setattr(f, "datetime", NewYearsEve)
    monkeypatch.setattr(f, "DAYS", 2)
    monkeypatch.setattr(f, "facts", lambda coins: FACTS)
    monkeypatch.setattr(f, "activity", lambda coins, days, root: {"SOL": [9000.0, 1.0], "MINA": [10.0, 1.0]})
    monkeypatch.setattr(f, "FEWEST_COINS", 1)
    monkeypatch.setattr(f, "fetch_funding", lambda *a, **k: None)
    (tmp_path / "configs").mkdir()
    (tmp_path / "exams").mkdir()
    (tmp_path / "configs/real_bands.json").write_text("{}")
    f.lock(date(2027, 1, 1), tmp_path)
    return tmp_path


def record(monkeypatch, root, missing):
    lost = {date(2027, 1, 1) + timedelta(days=k): x for k, x in enumerate(missing)}

    def day_of(coin, day, *_):
        if day not in lost:
            raise ValueError(f"{day} is not over yet")
        if lost[day] is None:
            raise FileNotFoundError(day)
        return SimpleNamespace(
            usable=True, gaps=[(h.midnight(day), h.midnight(day) + int(lost[day] * h.DAY_US))]
        )

    monkeypatch.setattr(h, "_live_day", day_of)
    for day in lost:
        (root / "data/live" / str(day)).mkdir(parents=True)
        (root / "data/live" / str(day) / "00.jsonl.gz").write_text("x")
    return list(lost)


def test_the_lock_records_the_coins_and_happens_once(locked):
    got = json.loads((locked / f.LOCK).read_text())
    assert got["coins"] == ["SOL"] and got["first"] == "2027-01-01" and got["facts"] == FACTS
    with pytest.raises(FileExistsError):
        f.lock(date(2027, 1, 1), locked)


def test_the_first_day_must_not_have_begun(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="begun"):
        f.lock(date(2026, 12, 25), tmp_path)


def test_it_cannot_open_early(monkeypatch, locked):
    record(monkeypatch, locked, [0.0])
    with pytest.raises(ValueError, match="not over"):
        f.open_test(locked)
    assert not (locked / "exams/freeze.json").exists()
    with pytest.raises(PermissionError):
        check_access("SOL", date(2027, 1, 1), "peeking", locked)


def test_bad_days_are_replaced_and_opening_unlocks_the_recordings(monkeypatch, locked):
    days = record(monkeypatch, locked, [0.02, 0.0, None, 0.001])
    assert f.open_test(locked) == [days[1], days[3]]
    check_access("SOL", days[1], "final test", locked)
    first = (locked / f.OPENED).read_text()
    assert f.open_test(locked) == [days[1], days[3]] and (locked / f.OPENED).read_text() == first
    (locked / "exams/freeze.json").unlink()  # as after a crash halfway through opening
    monkeypatch.setattr(f, "facts", lambda coins: 1 / 0)  # no longer asked
    f.open_test(locked)
    check_access("SOL", days[1], "final test", locked)
    (locked / "data/live" / str(days[1]) / "00.jsonl.gz").write_text("y")
    with pytest.raises(PermissionError, match="data changed"):
        f.open_test(locked)


def test_any_change_stops_it(monkeypatch, locked):
    record(monkeypatch, locked, [0.0, 0.0])
    monkeypatch.setattr(f, "facts", lambda coins: FACTS | {"maker": "0.0002"})
    with pytest.raises(PermissionError, match="exchange"):
        f.open_test(locked)
    monkeypatch.setattr(f, "facts", lambda coins: FACTS)
    (locked / "configs/real_bands.json").write_text('{"x": 1}')
    with pytest.raises(PermissionError, match="real_bands"):
        f.open_test(locked)
    assert not (locked / "exams/freeze.json").exists()


def test_every_file_the_score_runs_through_is_locked():
    ask = "import sys, skew.final; print(*(m for m in sys.modules if m.startswith('skew.')))"
    out = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, check=True).stdout
    used = {f"src/skew/{m.removeprefix('skew.')}.py" for m in out.split()}
    assert used <= set(f.FILES), used - set(f.FILES)
    assert "src/skew/sweep.c" in f.FILES and "agents/lean/final_*.pt" in f.FILES


def saved(folder, made):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "recorded_strict.npz", **made)


def test_the_report(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "bots", lambda: [SimpleNamespace(stem="bot_1"), SimpleNamespace(stem="bot_2")])
    made = scores(FORMULAS | {"bot_1": 1.5, "bot_2": 1.7})
    saved(tmp_path, made)
    out = f.report(tmp_path, [date(2027, 1, 1)], [("C0", date(2027, 1, 1)), ("GONE", date(2027, 1, 1))])
    assert out["outcome"] == "Wins" and out["ten_percent_mark"] and out["main"]["lead"] == pytest.approx(0.2)
    names = list(FORMULAS)
    assert out["against_each"][names[1]]["lead"] == pytest.approx(1 - 1.6 / 2.1)
    assert out["maker_fee"]["1.5"] == pytest.approx(1 - 3.1 / 3.5)
    assert out["maker_fee"]["0.8"] == pytest.approx(1 - 2.4 / 2.8)
    assert out["no_windows"] == ["C0 2027-01-01", "GONE 2027-01-01"]  # the made-up days are D0 and D1
    assert out["settings_ahead"] == [3, 3]  # the usual one, and two other fees


def test_a_tie_is_called_a_match(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "bots", lambda: [SimpleNamespace(stem="bot_1")])
    saved(tmp_path, scores(FORMULAS | {"bot_1": 2.04}))
    out = f.report(tmp_path, [date(2027, 1, 1)], [])
    assert out["outcome"] == "Matches" and not out["ten_percent_mark"]


def test_judging_waits_for_every_delay(monkeypatch, tmp_path):
    for name in ("recorded_strict", "0_strict", "100_strict", "500_strict", "1000_generous"):
        (tmp_path / f"{name}.npz").write_text("")
    assert f.unplayed(tmp_path) == ["1000"]
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError, match="never opened"):
        f.judge()
    (tmp_path / "exams").mkdir()
    (tmp_path / f.OPENED).write_text("{}")
    with pytest.raises(FileNotFoundError, match="recorded"):
        f.judge()
