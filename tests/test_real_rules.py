import json

import numpy as np
import pytest
import torch

from skew import real_rules as rr
from skew import replay as fast
from skew import windows as w
from skew.data import CONFIGS
from skew.views import CAP
from tests.test_replay import busy_market


def batch(n=6, seed=0):
    """Made-up markets with random things to see."""
    b = fast.outcomes([busy_market(s) for s in range(n)])
    gen = torch.Generator().manual_seed(seed)
    b.seen = torch.randn(b.seen.shape, generator=gen)
    b.seen[..., :6] = b.seen[..., :6].abs().clamp(0.05, 1.5)
    b.seen[..., 12] = b.seen[..., 12].abs()
    b.spread_bps = torch.full((n,), 2.0)
    b.seen[..., w.NAMES.index("spread_bps")] = 2.0
    return b


def test_view_shows_the_market_and_every_inventory():
    b = batch()
    v = rr.view_of(b)
    assert v.inv.shape == (6 * w.SECONDS, 2 * CAP + 1) and v.inv[7].tolist() == list(range(-CAP, CAP + 1))
    at = lambda name: b.seen[2, 30, w.NAMES.index(name)].item()
    k = 2 * w.SECONDS + 30
    assert v.flow_slow[k, 0].item() == at("flow_slow") and v.imbalance[k, 0].item() == at("imbalance")
    assert v.best[k, 0].tolist() == [at("best_ask"), at("best_bid")]


@pytest.mark.parametrize("name", list(rr.SPECS))
def test_every_formula_gives_a_full_table(name):
    b, spec = batch(2), rr.SPECS[name]
    table = rr.table_of(spec.build(spec.start), b)
    assert table.shape == (2, w.SECONDS, 13, 5) and torch.isfinite(table).all()
    assert len(spec.start) == len(spec.width)


def test_all_formulas_get_the_same_inputs(monkeypatch):
    b, shown = batch(2), []
    real = rr.view_of
    monkeypatch.setattr(rr, "view_of", lambda x: shown.append(real(x)) or shown[-1])
    for spec in rr.SPECS.values():
        rr.table_of(spec.build(spec.start), b)
    assert len(shown) == len(rr.SPECS)
    for v in shown[1:]:
        for a, c in zip(vars(shown[0]).values(), vars(v).values()):
            assert torch.equal(a, c)


def test_rule_leans_the_right_way():
    b = batch(1)
    for name, settings in (("imbalance", {"book": 0.5}), ("btc_5", {"btc_5": 0.1})):
        b.seen[..., :] = 0.5
        b.seen[..., w.NAMES.index(name)] = 2.0  # buyers are waiting, or bitcoin just rose
        p = rr.SPECS["rule"].start.clone()
        p[-5:] = 0
        plain = rr.table_of(rr.SPECS["rule"].build(p), b)
        p[-5 + ["book", "ret_fast", "btc_1", "btc_5", "btc_wide"].index(list(settings)[0])] = 0.2
        leaning = rr.table_of(rr.SPECS["rule"].build(p), b)
        assert (leaning[..., 0] > plain[..., 0]).all()  # sells for more
        assert (leaning[..., 1] < plain[..., 1]).all()  # and buys closer


def test_prediction_finds_a_planted_signal_and_nothing_in_noise():
    b = batch(40)
    gen = torch.Generator().manual_seed(7)
    b.move = torch.randn(b.move.shape, generator=gen) * b.spread_bps[:, None]
    b.stale = torch.zeros_like(b.stale)
    k = w.NAMES.index("imbalance")
    signal = b.seen[..., k].clone()
    b.move = b.move + 0.8 * signal * b.spread_bps[:, None]
    # the imbalance now says where the price goes in the next second
    train, test = fast.part(b, slice(0, 25)), fast.part(b, slice(25, 40))
    assert rr.explained(rr.fit_prediction(train), test) > 0.02
    mixed = fast.part(b, slice(0, 25))
    mixed.seen = mixed.seen.flatten(0, 1)[torch.randperm(25 * w.SECONDS, generator=gen)].view_as(mixed.seen)
    assert rr.explained(rr.fit_prediction(mixed), test) < 0.002


def test_shuffled_answers_give_no_edge():
    b = batch(40)
    b.seen[..., w.NAMES.index("ret_fast")] = b.move / b.spread_bps[:, None]  # a perfect signal
    train, test = fast.part(b, slice(0, 25)), fast.part(b, slice(25, 40))
    honest = rr.explained(rr.fit_prediction(train), test)
    train.move = train.move.roll(1, 0)  # every window gets another one's answers
    assert honest > 0.05 and rr.explained(rr.fit_prediction(train), test) < 0.002


def test_prediction_and_its_formula_use_different_days():
    labels = [("A", "2026-05-01"), ("A", "2026-06-01"), ("B", "2025-07-01"), ("B", "2026-12-25")]
    assert rr.rows_of(labels, later=False).tolist() == [0, 2]
    assert rr.rows_of(labels, later=True).tolist() == [1, 3]


def test_tuning_refuses_missing_days_and_days_kept_for_choosing():
    with pytest.raises(ValueError, match="no windows"):
        rr.rows_of([("A", "2026-05-01")], later=True)
    with pytest.raises(ValueError, match="kept for choosing"):
        rr.rows_of([("A", "2026-06-01"), ("A", "2026-12-26")], later=True)


def test_tuned_rules_file_covers_every_formula_and_bonus():
    path = CONFIGS / "real_rules.json"
    if not path.exists():
        pytest.skip("not tuned yet")
    saved = json.loads(path.read_text())
    assert set(saved["formulas"]) == set(rr.SPECS)
    for rows in saved["formulas"].values():
        assert [r["bonus"] for r in rows] == list(rr.BONUSES)


def test_blank_quotes_when_told_to_stop():
    b = batch(1)
    p = rr.SPECS["fixed"].start.clone()
    p[-1] = np.log(0.01)  # a cutoff nothing gets under
    s = fast.summary(rr.table_of(rr.SPECS["fixed"].build(p), b), b)
    assert s["fills"].item() == pytest.approx(0, abs=1e-3)


def test_bands_split_windows_by_spread_and_keep_the_day_rules():
    b = batch(4)
    b.spread_bps = torch.tensor([0.5, 2.0, 3.0, 50.0])
    assert rr.band_of(b).tolist() == [0, 1, 2, len(rr.EDGES)]
    labels = [("A", "2025-07-01"), ("A", "2026-07-01"), ("A", "2026-07-01"), ("A", "2026-12-25")]
    assert rr._rows_for("rule", b, labels, 0).tolist() == [0]
    assert rr._rows_for("prediction", b, labels, 0).tolist() == []  # an early day: the regression saw it
    assert rr._rows_for("prediction", b, labels, None).tolist() == [1, 2, 3]
    names = [j["name"] for j in rr.band_jobs()]
    assert len(set(names)) == len(names) == 5 * 6 * 2 * 6  # every formula at the usual delay


def test_each_window_is_played_with_the_settings_of_its_own_range():
    b = batch(3)
    b.spread_bps = torch.tensor([0.5, 2.0, 50.0])
    near, far = rr.SPECS["fixed"].start.clone(), rr.SPECS["fixed"].start.clone()
    far[0] += 1
    row = {"bonus": 1.6, "bands": [near.tolist(), far.tolist(), None, None, None, None]}
    got = rr.banded_table("fixed", row, b)
    plain = lambda p, k: rr.table_of(rr.SPECS["fixed"].build(p), fast.part(b, slice(k, k + 1)))[0]
    assert torch.equal(got[0], plain(near, 0)) and torch.equal(got[1], plain(far, 1))
    s = fast.summary(got, b)
    assert s["fills"][2] < 1e-9 and s["hedges"][2] < 1e-9  # no setting: better not to quote
