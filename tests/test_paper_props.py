"""Numerical checks of the statements in the AuRo article's Section 3.3 (Propositions 1-3).

They test mathematics that should already hold: a failure means a statement is wrong, not the code.
"""

from __future__ import annotations

import numpy as np


def test_value_bound_exact_on_empirical_distribution():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 3)) * 0.3
    c = np.array([0.1, -0.2, 0.05])
    lip = 1 / 0.4
    q = lambda x: np.clip(1 - np.linalg.norm(x - c, axis=-1) / 0.4, 0, 1)
    v = q(a).mean()
    for x in rng.normal(size=(50, 3)) * 0.5:
        risk = np.linalg.norm(x - a, axis=1).mean()
        assert abs(q(x) - v) <= lip * risk + 1e-12


def test_isotropic_risk_nondecreasing_in_distance_to_mean():
    rng = np.random.default_rng(1)
    mu = np.array([0.3, 0.0, 0.0])
    samples = mu + rng.normal(size=(200_000, 3))
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    risk = [np.linalg.norm(mu + r * u - samples, axis=1).mean() for r in (0, 0.25, 0.5, 1, 2)]
    assert all(b >= a - 1e-3 for a, b in zip(risk, risk[1:]))
    assert risk[0] == min(risk)


def _medoid(paths: np.ndarray) -> int:
    d = np.linalg.norm(paths[:, None] - paths[None], axis=-1).mean(-1)  # (1/h) sum_t |p_t(x) - p_t(y)|
    return int(d.sum(1).argmin())


def test_zero_drift_fan_medoid_is_the_short_sample():
    h, steps = 10, np.arange(1, 11)[:, None] / 10
    ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(20)], 1)
    long_rays = steps[None] * dirs[:, None]  # (20, h, 3), amplitude 1
    short = 0.25 * steps * np.array([np.cos(0.3), np.sin(0.3), 0.0])  # amplitude 0.25
    paths = np.concatenate([long_rays, short[None]])
    assert paths.shape == (21, h, 3)
    assert _medoid(paths) == 20


def _length(p: np.ndarray) -> float:
    inc = np.diff(np.concatenate([np.zeros((1, 3)), p]), axis=0)
    return float(np.linalg.norm(inc, axis=1).sum())


def test_mean_path_not_longer_than_average_path():
    rng = np.random.default_rng(2)
    paths = np.cumsum(rng.normal(size=(20, 10, 3)), axis=1)
    assert _length(paths.mean(0)) <= np.mean([_length(p) for p in paths])
    unit = rng.normal(size=(10, 3))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    coll = np.cumsum(rng.uniform(0.1, 2.0, size=(20, 10, 1)) * unit[None], axis=1)
    assert abs(_length(coll.mean(0)) - np.mean([_length(p) for p in coll])) < 1e-12


def _simplex_with_outliers(dist: float) -> np.ndarray:
    n, k = 5, 2
    inl = np.eye(n) / np.sqrt(2)  # unit edge in R^5
    centre = inl.mean(0)
    r = np.linalg.norm(inl[0] - centre)
    axis = np.zeros(n + 1)
    axis[n] = 1.0
    inl = np.concatenate([inl, np.zeros((n, 1))], 1)
    out = np.concatenate([centre, [0.0]]) + np.sqrt(dist**2 - r**2) * axis
    return np.concatenate([inl, np.repeat(out[None], k, 0)])


def test_outlier_threshold_is_tight():
    pts = _simplex_with_outliers(4 / 3)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    assert np.allclose(d[:5, :5][~np.eye(5, dtype=bool)], 1.0)
    assert np.allclose(d[:5, 5:], 4 / 3)
    s = d.sum(1)
    assert abs(s[0] - s[5]) < 1e-9
    s = np.linalg.norm(
        _simplex_with_outliers(4 / 3 * 1.01)[:, None] - _simplex_with_outliers(4 / 3 * 1.01)[None], axis=-1
    ).sum(1)
    assert s.argmin() < 5


def test_outlier_probability_respects_chernoff_bound():
    # Proposition 2 (random clause): inliers in a ball of diameter 1, outliers at distance >= alpha;
    # P(medoid is an outlier) <= exp(-N KL(kappa_alpha || beta)) for beta < kappa_alpha = (alpha-1)/(2alpha-1).
    rng = np.random.default_rng(0)
    N, alpha, beta, trials = 20, 4.0, 0.15, 20000
    kappa = (alpha - 1) / (2 * alpha - 1)
    kl = kappa * np.log(kappa / beta) + (1 - kappa) * np.log((1 - kappa) / (1 - beta))
    hits = 0
    for _ in range(trials):
        out = rng.random(N) < beta
        pts = rng.uniform(-0.35, 0.35, (N, 2))  # inliers: diameter <= 1
        pts[out] += np.array([alpha + 1.0, 0.0]) + rng.uniform(0, 3, (out.sum(), 2))
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1).sum(1)
        hits += out[d.argmin()]
    assert hits / trials <= np.exp(-N * kl)
