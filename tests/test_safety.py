import pathlib
import re

BANNED = r"/exchange\b|private_key|secret_key|eth_account|sign_l1_action|wallet\.sign"


def test_no_trading_code():
    files = list(pathlib.Path("src").rglob("*.py"))
    assert files
    for f in files:
        assert not re.search(BANNED, f.read_text(), re.I), f
