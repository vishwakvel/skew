import json
import os
import subprocess
import sys
from datetime import date

import numpy as np
import pytest

from skew import rehearsal as h
from skew import real_rules as rr
from skew.referee import request_cost


def setting(name):
    """The files one delay setting uses, as a fresh process sees them."""
    ask = "from skew import real_rules as r; print(r.FIT, r.PREDICTION.name, r.RULES.name, *r.DELAYS[r.SETTING])"
    run = subprocess.run(
        [sys.executable, "-c", ask], env=os.environ | {"SKEW_DELAY": name}, capture_output=True, text=True
    )
    return run.stdout.split(), run.stderr


def test_each_delay_has_its_own_formulas_and_data():
    assert setting("recorded")[0] == [
        *("data/windows/fit.pt", "real_prediction.json", "real_rules.json", "None", "200000")
    ]
    assert setting("500")[0] == [
        *("data/windows/fit_500.pt", "real_prediction_500.json", "real_rules_500.json", "300000", "200000")
    ]
    assert "unknown delay" in setting("77")[1]


def scores(costs, fills=(10.0, 30.0, 40.0, 50.0, 60.0, 70.0), coins=6, days=2, requests=0.0):
    """Made-up results. `costs` gives each maker's cost per fill, the same everywhere."""
    n = coins * days * 48
    out = {
        "coin": np.repeat([f"C{k}" for k in range(coins)], n // coins),
        "day": np.tile(np.repeat([f"D{k}" for k in range(days)], 48), coins),
        "hour": np.tile(np.arange(48) // 2, coins * days),
    }
    for name, cost in costs.items():
        f = np.tile(np.array(fills)[:, None], n)
        out[f"{name}|fills"], out[f"{name}|profit"] = f, -cost * f
        out[f"{name}|requests"], out[f"{name}|dollars"] = np.full_like(f, requests), 100 * f
        out[f"{name}|hedges"] = np.zeros_like(f)
    return out


FORMULAS = {n: 2.0 + 0.1 * k for k, n in enumerate(rr.SPECS)}


def test_lead_is_against_the_cheapest_formula_at_equal_volume():
    s = h.Scores(scores(FORMULAS | {"bot_1": 1.5, "bot_2": 1.7}))
    assert s.lead(["bot_1", "bot_2"]) == pytest.approx(1 - 1.6 / 2.0)
    v = h.verdict(s, ["bot_1", "bot_2"], draws=50)
    assert v["lead_by_seed"] == pytest.approx([0.25, 0.15]) and v["go"]
    assert v["interval_by_coin"] == pytest.approx([0.2, 0.2])


def test_score_by_coin_counts_the_bonus():
    made = scores({"rule": 2.0})
    made["rule|profit"][:, made["coin"] == "C1"] = 0
    got = h.Scores(made).score_by_coin("rule")
    fills = np.array([10.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    assert got[1] == pytest.approx((np.array(rr.BONUSES) * fills).mean())
    assert got[0] == pytest.approx(got[1] - (2 * fills).mean())


def test_one_seed_behind_is_not_a_go():
    v = h.verdict(h.Scores(scores(FORMULAS | {"bot_1": 1.0, "bot_2": 2.05})), ["bot_1", "bot_2"], draws=20)
    assert v["lead"] > 0 and not v["go"]


def test_a_lead_from_one_coin_is_not_a_go():
    made = scores(FORMULAS | {"bot_1": 2.02})
    made["bot_1|profit"][:, made["coin"] == "C0"] = 0
    v = h.verdict(h.Scores(made), ["bot_1"], draws=300)
    assert v["lead"] > 0 and v["interval_by_coin"][0] < 0 and not v["go"]


def test_volumes_a_maker_never_reaches_are_left_out():
    made = scores(FORMULAS | {"bot_1": 1.5})
    made["bot_1|fills"] = made["bot_1|fills"] * 40 / 70  # at most 40 a window
    made["bot_1|profit"] = -1.5 * made["bot_1|fills"]
    s = h.Scores(made)
    assert np.isnan(s.cost("bot_1")[-1]) and s.lead(["bot_1"]) == pytest.approx(0.25)


def test_requests_beyond_the_allowance_are_charged_once_for_the_whole_test():
    fills = 50.0
    s = h.Scores(scores({"rule": 2.0}, requests=100 * fills + 1000))
    k = 3  # the bonus with 50 fills a window
    n = len(s.coin)
    owed = request_cost(n * (100 * fills + 1000), n * 100 * fills)
    assert s.charge("rule")[k] == pytest.approx(owed / (n * 100 * fills) * 1e4)
    free = h.Scores(scores({"rule": 2.0}, requests=5.0))
    assert free.charge("rule").max() == 0


def test_real_makers_are_judged_like_our_fills():
    second = 1_000_000
    quotes_ts = np.array([0, 50, 70]) * second
    mids = np.array([100.0, 100.0, 101.0])
    # someone sold to a taker at 100.2, and 60 s later the middle is 101: 80 bps worse for the seller
    got = h.after_a_minute(quotes_ts, mids, np.array([10 * second]), np.array([1]), np.array([100.2]))
    assert got[0] == pytest.approx((100.2 - 101) / 100.2 * 1e4)
    got = h.after_a_minute(quotes_ts, mids, np.array([10 * second]), np.array([-1]), np.array([99.8]))
    assert got[0] == pytest.approx((101 - 99.8) / 99.8 * 1e4)


def test_a_trade_on_a_boundary_belongs_to_the_window_that_is_ending():
    second = 1_000_000
    begins = np.array([0, 400, 1200]) * second + 200_000  # the third window follows a gap
    ts = begins[[0, 0, 1, 1, 2, 2]] + np.array([0, 1, 0, 400 * second, 0, 400 * second + 1])
    assert h.in_windows(ts, begins).tolist() == [False, True, True, True, False, False]


def test_the_last_days_stay_shut_until_the_rules_are_locked(tmp_path):
    with pytest.raises(PermissionError, match="locked"):
        h.check_open([date(2026, 12, 29)], tmp_path)
    h.check_open([date(2026, 12, 28)], tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/real_rules.json").write_text("{}")
    h.lock(tmp_path)
    h.check_open([date(2026, 12, 29)], tmp_path)
    with pytest.raises(FileExistsError):
        h.lock(tmp_path)
    (tmp_path / "configs/real_rules.json").write_text('{"changed": 1}')
    with pytest.raises(PermissionError, match="changed"):
        h.check_open([date(2026, 12, 29)], tmp_path)
    assert json.loads((tmp_path / h.LOCK).read_text())["rules"]["volumes"] == list(h.VOLUMES)
