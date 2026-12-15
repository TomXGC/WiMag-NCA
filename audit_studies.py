"""Offline reconstruction of the three studies. No torch, GPU or training needed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results_wimag_ilc"
OUT = ROOT / "results_wimag_studies"
MODELS = {"full", "drop_common", "drop_strong", "drop_difference", "linear"}
XY, PRED = ["x", "y"], ["pred_x", "pred_y"]


def read(name, directory=OUT):
    return pd.read_csv(directory / (name + ".csv"), float_precision="round_trip")


@pytest.fixture(scope="module")
def splits():
    original = json.loads((BASE / "run_manifest.json").read_text(encoding="utf8"))
    assert original["seed"] == 42 and len(original["folds"]) == 5
    return original["folds"]


@pytest.fixture(scope="module")
def samples():
    frame = read("samples", BASE).set_index("row_id", verify_integrity=True)
    np.testing.assert_array_equal(frame.index, np.arange(957))
    return frame


@pytest.fixture(scope="module")
def predictions():
    frame = read("oof_predictions")
    assert set(frame.model) == MODELS
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    assert not frame.duplicated(["model", "row_id"]).any()
    return {m: g.set_index("row_id").sort_index() for m, g in frame.groupby("model")}


def test_study_settings_and_inputs(splits):
    info = json.loads((OUT / "manifest.json").read_text(encoding="utf8"))
    assert [info[k] for k in ("seed", "epochs", "batch", "lr", "optimizer")] == [
        42, 35, 256, 0.025, "AdamW"]
    assert info["zeroed_indices"] == {
        "drop_common": [0], "drop_strong": [1, 2], "drop_difference": [3, 4, 5, 6]}
    assert info["parameters"] == {m: 116 if m == "linear" else 417 for m in MODELS}
    for f, logged in zip(splits, info["folds"], strict=True):
        assert logged["fold"] == f["fold"] and logged["seed"] == 41 + f["fold"]
        assert logged["wifi"] == f["training_ap"]
    for key, path in {"parent_manifest": BASE / "run_manifest.json",
                      "parent_oof": BASE / "oof_predictions.csv",
                      "weights": OUT / "neighbors.npz",
                      "oof": OUT / "oof_predictions.csv"}.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"][key], path


def test_all_models_have_same_held_out_rows(splits, samples, predictions):
    expected = np.zeros(len(samples), dtype=int)
    for k, f in enumerate(splits, 1):
        assert f["fold"] == k
        assert not expected[f["test"]].any()
        expected[f["test"]] = k
        assert sorted(f["outer"] + f["purged_outer"] + f["test"]) == list(samples.index)
        train, test = samples.loc[f["outer"]], samples.loc[f["test"]]
        assert set(train.trace).isdisjoint(test.trace)
        assert set(train.point).isdisjoint(test.point)
        assert set(map(tuple, train[XY].values)).isdisjoint(map(tuple, test[XY].values))
    assert (expected > 0).all()
    for frame in predictions.values():
        np.testing.assert_array_equal(frame.index, samples.index)
        np.testing.assert_array_equal(frame.fold, expected)
        np.testing.assert_allclose(frame[XY], samples[XY], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(frame.trace, samples.trace)
        np.testing.assert_array_equal(frame.point, samples.point)


def test_full_reproduces_archived_predictions(predictions):
    original = read("oof_predictions", BASE)
    old = original[original.model == "WiMag-NCA"].set_index("row_id").sort_index()
    current = predictions["full"]
    np.testing.assert_array_equal(old.index, current.index)
    np.testing.assert_array_equal(old.fold, current.fold)
    np.testing.assert_array_equal(old[PRED].astype("float32"), current[PRED].astype("float32"))
    np.testing.assert_allclose(old.distance, current.distance, rtol=0, atol=2e-9)


def test_metrics_from_coordinates(predictions):
    summary = read("summary").set_index("model", verify_integrity=True)
    detail = read("fold_metrics").set_index(["model", "fold"], verify_integrity=True)
    assert set(summary.index) == MODELS
    assert len(detail) == 5 * len(MODELS)
    for name, subset in [("feature_ablation", MODELS - {"linear"}),
                         ("scoring_comparison", {"full", "linear"})]:
        table = read(name).set_index("model", verify_integrity=True)
        assert set(table.index) == subset
        pd.testing.assert_frame_equal(table.sort_index(), summary.loc[sorted(subset)])
    for model, frame in predictions.items():
        d = np.hypot(frame.pred_x - frame.x, frame.pred_y - frame.y)
        np.testing.assert_allclose(d, frame.distance, rtol=0, atol=1e-9)
        stats = []
        for k, rows in frame.groupby("fold"):
            e = d.loc[rows.index]
            xy = rows[XY].to_numpy()
            r2 = 1 - (e**2).sum() / ((xy - xy.mean(axis=0))**2).sum()
            values = {"mae": e.mean(), "rmse": np.sqrt((e**2).mean()), "r2": r2}
            values.update({f"within_{m}m": (e <= m).mean() for m in (2, 5, 10)})
            stats.append(values)
            row = detail.loc[model, k]
            for col, value in dict(values, n=len(e), p90=np.quantile(e, .9)).items():
                assert row[col] == pytest.approx(value, abs=1e-8)
        folds = pd.DataFrame(stats)
        expected = {"p90": np.quantile(d, .9), "pooled_mae": d.mean()}
        expected.update({f"hits_{m}m": (d <= m).sum() for m in (2, 5, 10)})
        for metric in folds:
            expected[metric + "_mean"] = folds[metric].mean()
            expected[metric + "_std"] = folds[metric].std(ddof=1)
        for col in ("mae_mean", "rmse_mean", "p90"):
            expected["delta_" + col] = expected[col] - summary.loc["full", col]
        expected["folds_lower_mae_than_full"] = (
            folds.mae.values < detail.loc["full"].sort_index().mae.values - 1e-9).sum()
        for col, value in expected.items():
            assert summary.loc[model, col] == pytest.approx(value, abs=1e-8)


def test_reference_banks_and_uncertainty(splits, samples, predictions):
    """Compute U only from training coordinates, test predictions and saved weights."""
    full = predictions["full"]
    observed = read("reliability").set_index("row_id", verify_integrity=True).sort_index()
    np.testing.assert_array_equal(observed.index, samples.index)
    np.testing.assert_array_equal(observed.fold, full.fold)
    np.testing.assert_allclose(observed.distance, full.distance, rtol=0, atol=1e-8)
    with np.load(OUT / "neighbors.npz", allow_pickle=False) as archive:
        for f in splits:
            k = f["fold"]
            tr, te = archive[f"train_{k}"], archive[f"test_{k}"]
            np.testing.assert_array_equal(tr, f["outer"])
            np.testing.assert_array_equal(te, f["test"])
            weights = archive[f"weights_{k}"].astype(np.float64)
            assert weights.shape == (len(te), len(tr))
            assert np.isfinite(weights).all() and (weights >= 0).all()
            np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-6)
            refs = samples.loc[tr, XY].values
            pred = full.loc[te, PRED].values
            # The saved coordinates used GPU float32 reductions over ~500 references.
            np.testing.assert_allclose(weights @ refs, pred, rtol=0, atol=5e-4)
            squared = ((refs[None] - pred[:, None])**2).sum(axis=2)
            u = np.sqrt((weights * squared).sum(axis=1))
            np.testing.assert_allclose(observed.loc[te, "u"], u, rtol=1e-6, atol=1e-6)


def test_spearman_and_global_quartiles():
    frame = read("reliability")
    assert len(frame) == 957 and np.isfinite(frame[["u", "distance"]]).all().all()
    corr = read("correlations").set_index("scope", verify_integrity=True)
    subsets = {"all": frame, **{f"fold_{k}": g for k, g in frame.groupby("fold")}}
    for name, rows in subsets.items():
        rho = spearmanr(rows.u, rows.distance).statistic
        assert corr.loc[name, "n"] == len(rows)
        assert corr.loc[name, "spearman"] == pytest.approx(rho, abs=1e-9)
    edges = np.quantile(frame.u, [.25, .5, .75])
    groups = np.digitize(frame.u, edges, right=True) + 1
    np.testing.assert_array_equal(groups, frame.quartile)
    table = read("quartiles").set_index("quartile", verify_integrity=True)
    assert set(table.index) == {1, 2, 3, 4}
    bounds = np.r_[frame.u.min(), edges, frame.u.max()]
    np.testing.assert_allclose(table.sort_index().u_lower, bounds[:-1])
    np.testing.assert_allclose(table.sort_index().u_upper, bounds[1:])
    for q in table.index:
        d = frame.distance[groups == q].values
        assert table.loc[q, "n"] == len(d)
        assert table.loc[q, "over20_count"] == (d > 20).sum()
        np.testing.assert_allclose(table.loc[q, ["mae", "p90", "over20_rate"]].to_numpy(float),
                                   [d.mean(), np.quantile(d, .9), (d > 20).mean()], atol=1e-9)
