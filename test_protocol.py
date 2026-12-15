"""Exercise held-out route isolation and basic geometry on synthetic inputs."""
import numpy as np
import pandas as pd
import pytest

from ilc_baselines import planar_scores
from run_ilc import active_columns, split_checked


def test_route_holdout_and_coordinate_purge():
    # Every route passes the same entrance (point 0) and one private point.
    ids = np.arange(30)
    frame = pd.DataFrame({"trace": np.repeat(ids, 2),
                          "point": np.column_stack([np.zeros_like(ids), ids + 1]).ravel()})
    splits = list(split_checked(frame))
    assert len(splits) == 5
    assert all(len(f.purged_outer) == 24 and len(f.outer) == 24 for f in splits)
    assert all((frame.point.iloc[f.outer] != 0).all() for f in splits)
    np.testing.assert_array_equal(np.sort(np.concatenate([f.test for f in splits])), frame.index)


def test_training_vocabulary_ignores_test_scans():
    frame = pd.DataFrame({"WAP0001": [-65] * 6, "WAP0002": [-50] * 4 + [-110, -44]})
    assert active_columns(frame, np.arange(5)) == ["WAP0001", "GeoX", "GeoY", "GeoZ"]


def test_planar_distance_and_rejection_of_broadcasting():
    truth = np.array([[0., 0.], [1., 1.]])
    predicted = np.array([[3., 4.], [1., 1.]])
    result = planar_scores(truth, predicted)
    assert result["mae"] == pytest.approx(2.5)
    assert result["rmse"] == pytest.approx(np.sqrt(12.5))
    with pytest.raises(ValueError):
        planar_scores(truth, predicted[:, :1])
