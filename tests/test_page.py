import json

from skew import page


def test_costs_add_up_and_a_half_written_line_is_skipped(tmp_path):
    row = lambda start, maker, profit, fills: json.dumps(
        {"start": start, "coin": "ADA", "maker": maker, "fills": fills, "profit": profit, "closing": 1.0}
    )
    lines = [
        row(1_000_000, "agent", -9.0, 10),
        row(2_000_000, "agent", -49.0, 10),
        row(2_000_000, "rule", 3.0, 4),
    ]
    (tmp_path / "results-0.jsonl").write_text("\n".join(lines) + '\n{"start": 3')
    (tmp_path / "alive-0.json").write_text(json.dumps({"now": 100_000_000, "trading": ["ADA", "<SOL>"]}))
    d = page.gather(tmp_path, now=101)
    assert [p["agent"] for p in d["points"]] == [1.0, 3.0]  # (9+1)/10, then (10+50)/20
    assert d["points"][1]["rule"] == -0.5 and d["points"][0]["rule"] is None
    assert d["alive"] and d["trading"] == 2 and d["fills"] == {"agent": 20, "rule": 4, "glft": 0}
    assert not page.gather(tmp_path, now=200)["alive"]
    page.write(tmp_path)
    html = (tmp_path / "live.html").read_text()
    assert "SOL" not in html and "/*DATA*/" not in html
