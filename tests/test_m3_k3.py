import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m3_k3 as m  # noqa: E402


def test_k3_verdicts():
    assert m.k3_verdict(-2.9, -8.0, -4.0, -2.0, 1.5) == {"verdict": "BELOW", "hypothesis": "H1 metric"}
    assert m.k3_verdict(-2.9, -5.0, -1.0, -5.0, -1.0) == {"verdict": "FOLLOWS", "hypothesis": "H2 clustering"}
    assert m.k3_verdict(-2.9, -8.0, -4.0, -5.0, -1.0)["hypothesis"] == "H3 mixed"


def test_m3b_verdicts():
    assert m.m3b_verdict(-2.0, 1.5, 17.0, 12.6) == "FORM"
    assert m.m3b_verdict(-7.0, -3.0, 12.0, 12.6) == "SELECTOR"
    assert m.m3b_verdict(-7.0, -3.0, 9.0, 12.6) == "MIXED"


def test_choose_tau_and_match():
    c = m.choose_tau({1.3: 1.20, 1.4: 1.28, 1.5: 1.36}, 1.292)
    assert c["tau"] == 1.4 and c["matched"]
    assert not m.choose_tau({1.1: 1.0}, 1.292)["matched"]


def test_fit_forms_recovers_linear():
    R = np.linspace(0.7, 1.0, 7)
    f = m.fit_forms(R, 0.69 - 0.43 * R, 1.5, n_boot=50)
    assert abs(f["linear"]["pred"] - 100 * (0.69 - 0.43 * 1.5)) < 0.01
    lo, hi = f["linear"]["pi95"]
    assert lo < f["linear"]["pred"] < hi


def test_m3a_verdicts():
    forms = {"linear": {"pred": 2.8, "pi95": [0.5, 5.0]}, "exponential": {"pred": 12.5, "pi95": [11.0, 14.0]}}
    v = m.m3a_verdicts(13.0, 11.6, 14.4, forms)
    assert not v["linear"]["within_band"] and v["exponential"]["within_band"] and v["exponential"]["pi_overlaps"]
