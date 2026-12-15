"""Offline checks for the published fold tables. No raw scans or training needed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REF = Path(__file__).resolve().parent / "reference"


def test_main_five_fold_summary():
    main = REF / "main"
    info = json.loads((main / "selection.json").read_text(encoding="utf8"))
    assert sum(info["decisions"].values()) == info["raw_waypoints"] == 1034
    n = info["decisions"]["kept"]
    assert (n, info["traces"], info["positions"]) == (957, 159, 364)
    table = pd.read_csv(main / "main_results.csv").set_index("model", verify_integrity=True)
    assert set(table.index) == {"MLP", "RBF-SVR", "ModernNCA", "WiMag-NCA"}
    folds = pd.read_csv(main / "fold_metrics.csv")
    for model, row in table.iterrows():
        part = folds[folds.model == model]
        assert sorted(part.fold) == [1, 2, 3, 4, 5] and part.n.sum() == n
        for metric in ("mae", "rmse", "r2"):
            np.testing.assert_allclose(
                [part[metric].mean(), part[metric].std(ddof=1)],
                [row[metric + "_mean"], row[metric + "_std"]], rtol=1e-8,
            )
        for threshold in (2, 5, 10):
            hits = (part.n * part[f"within_{threshold}m"]).sum()
            np.testing.assert_allclose(hits, row[f"hits_{threshold}m"], atol=1e-7)
    mae = folds[folds.model.isin(table.index)].pivot(index="fold", columns="model", values="mae")
    assert mae.idxmin(axis=1).eq("WiMag-NCA").all()


def test_paired_ablation_and_scoring():
    base = pd.read_csv(REF / "main" / "fold_metrics.csv")
    study = REF / "studies"
    folds = pd.read_csv(study / "fold_metrics.csv")
    summary = pd.read_csv(study / "summary.csv").set_index("model", verify_integrity=True)
    assert set(summary.index) == {"full", "linear", "drop_common", "drop_strong", "drop_difference"}
    assert len(folds) == 25
    shared = ["fold", "n", "mae", "rmse", "r2"]
    np.testing.assert_allclose(
        base.loc[base.model == "WiMag-NCA", shared].sort_values("fold"),
        folds.loc[folds.model == "full", shared].sort_values("fold"), rtol=1e-8,
    )
    for model, row in summary.iterrows():
        block = folds[folds.model == model]
        assert sorted(block.fold) == [1, 2, 3, 4, 5] and block.n.sum() == 957
        np.testing.assert_allclose(
            block[["mae", "rmse", "r2"]].mean().values,
            row[["mae_mean", "rmse_mean", "r2_mean"]].values, rtol=1e-8,
        )
        assert row.folds_lower_mae_than_full == (block.delta_mae < 0).sum()
    assert (folds[folds.model == "linear"].delta_mae > 0).all()
    for name, targets in [
        ("scoring_comparison", ["full", "linear"]),
        ("feature_ablation", ["full", "drop_common", "drop_strong", "drop_difference"]),
    ]:
        rows = pd.read_csv(study / (name + ".csv")).set_index("model")
        pd.testing.assert_frame_equal(rows, summary.loc[targets])


def test_reliability_denominators_and_ranges():
    groups = pd.read_csv(REF / "studies" / "quartiles.csv").sort_values("quartile")
    corr = pd.read_csv(REF / "studies" / "correlations.csv").set_index("scope")
    assert groups.n.tolist() == [240, 239, 239, 239]
    assert groups.n.sum() == corr.loc["all", "n"] == corr.drop("all").n.sum()
    assert corr.spearman.between(-1, 1).all()
    np.testing.assert_allclose(groups.u_upper.values[:-1], groups.u_lower.values[1:])
    np.testing.assert_allclose(groups.over20_count / groups.n, groups.over20_rate)
