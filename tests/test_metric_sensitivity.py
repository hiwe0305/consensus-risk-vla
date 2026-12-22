import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import metric_sensitivity as ms  # noqa: E402


def test_two_medoids_splits_separated_groups_and_reports_larger():
    # distance matrix of 5 points on a line: {0, 0.1, 0.2} and {5, 5.1}
    x = np.array([0.0, 0.1, 0.2, 5.0, 5.1])
    D = np.abs(x[:, None] - x[None])
    labels, big, big_medoid = ms.two_medoids(D)
    assert set(np.flatnonzero(labels == labels[0])) == {0, 1, 2}
    assert big == labels[0]
    assert big_medoid == 1


def test_two_medoids_on_identical_points_does_not_crash():
    D = np.zeros((4, 4))
    labels, big, big_medoid = ms.two_medoids(D)
    assert labels.shape == (4,) and 0 <= big_medoid < 4
