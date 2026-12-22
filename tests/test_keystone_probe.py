import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import keystone_probe as kp  # noqa: E402
import medoid_risk as mr  # noqa: E402
from flowbased_aac.ccs import VARIANTS, select_chunk, select_keystone  # noqa: E402


def _pool(seed=0, n=20, h=10):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, h, 7))
    x[..., :3] = np.cumsum(rng.normal(0, 0.01, size=(n, h, 3)), axis=1)
    x[..., 3:6] = rng.normal(0, 0.05, size=(n, h, 3))
    x[..., 6] = 1.0
    return x


def test_picks_match_the_arms():
    pool = _pool(1)
    norm = pool * 3.0 + 0.1
    p = kp.picks(pool, norm)
    assert p["medoid"] == select_chunk(pool, 8, None, 0, VARIANTS["medoid"]).index
    assert p["keystone"] == select_keystone(norm)["index"]
    assert p["sample0"] == 0 and p["rank17"] not in (p["medoid"],)


def test_medoid_is_less_risky_than_rank17():
    pool, ref = _pool(2), _pool(3)
    r = kp.decision_risk(pool, pool, ref, mr.dist)
    assert r["medoid"] < r["sample0"] or r["medoid"] < 1.0
    assert r["medoid"] < r["rank17"]


def test_verdicts():
    assert kp.k1_verdict(-2.5, -5.5, -7.6, -3.3) == "BELOW"
    assert kp.k1_verdict(-2.5, -2.0, -4.0, 0.0) == "FOLLOWS"
    assert kp.k1_verdict(-2.5, 1.0, -0.5, 3.0) == "ABOVE"
    assert kp.m2_verdict(12.5) == "LINEAR" and kp.m2_verdict(15.5) == "LINEAR"
    assert kp.m2_verdict(17.1) == "FLATTENS" and kp.m2_verdict(9.0) == "STEEPER"
