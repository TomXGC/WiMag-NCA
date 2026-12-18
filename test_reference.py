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


SIX = REF / "six"
FULL = "WiMag-NCA-6"


def test_six_fold_tables_and_ablations():
    scores = pd.read_csv(SIX / "summary.csv", dtype={"params": str}).set_index("model", verify_integrity=True)
    detail = pd.read_csv(SIX / "fold_metrics.csv")
    assert len(scores) == 13 and set(detail.model) == set(scores.index)
    for name, count in [("main_results", 4), ("ablation_results", 8), ("version_comparison", 3)]:
        part = pd.read_csv(SIX / f"{name}.csv", dtype={"params": str}).set_index("model", verify_integrity=True)
        assert len(part) == count and FULL in part.index
        pd.testing.assert_frame_equal(part, scores.loc[part.index])
    for name, row in scores.iterrows():
        block = detail[detail.model == name].sort_values("fold")
        assert block.fold.tolist() == [1, 2, 3, 4, 5]
        assert block.n.tolist() == [216, 159, 189, 192, 201]
        for key in ("mae", "rmse", "r2", "excess20"):
            np.testing.assert_allclose([block[key].mean(), block[key].std()],
                                       [row[key + "_mean"], row[key + "_std"]])
        assert block.over20.sum() == row.over20 == 957 - row.hits_20m
        for k in (2, 5, 10):
            np.testing.assert_allclose((block.n * block[f"within_{k}m"]).sum(), row[f"hits_{k}m"])
    ci = pd.read_csv(SIX / "route_bootstrap.csv").set_index("model")
    assert ci.n_replicates.eq(5000).all()
    np.testing.assert_allclose(ci.delta_mae, scores.loc[ci.index, "mae_mean"] - scores.loc[FULL, "mae_mean"])


def test_six_paired_counts_and_reliability():
    scores = pd.read_csv(SIX / "main_results.csv").set_index("model")
    paired = pd.read_csv(SIX / "threshold_transitions.csv").set_index("baseline", verify_integrity=True)
    assert set(paired.index) == set(scores.index) - {FULL}
    for model, row in paired.iterrows():
        assert row.both_within20 + row.recovered + row.newly_over20 + row.both_over20 == row.n == 957
        assert row.recovered + row.both_over20 == scores.loc[model, "over20"]
        assert row.newly_over20 + row.both_over20 == scores.loc[FULL, "over20"]
        assert row.net_reduction == row.recovered - row.newly_over20
    q = pd.read_csv(SIX / "quartiles.csv")
    rho = pd.read_csv(SIX / "correlations.csv").set_index("scope")
    assert q.n.sum() == rho.loc["all", "n"] == rho.drop("all").n.sum() == 957
    assert q.over20_count.sum() == scores.loc[FULL, "over20"]
    np.testing.assert_allclose(q.over20_count / q.n, q.over20_rate)
    assert rho.spearman.between(-1, 1).all()


def test_six_initializations_match_main_run():
    seeds = pd.read_csv(SIX / "seed_metrics.csv")
    summary = pd.read_csv(SIX / "seed_summary.csv").set_index("model")
    assert not seeds.duplicated(["seed", "model"]).any()
    assert set(seeds.seed) == {42, 142, 242, 342, 442}
    assert len(summary) == 10 and seeds.groupby("model").size().eq(5).all()
    keys = ["mae", "rmse", "r2", "p90"]
    pd.testing.assert_frame_equal(seeds.groupby("model")[keys].mean(), summary[keys].sort_index())
    main = pd.read_csv(SIX / "summary.csv").set_index("model")
    base = seeds[seeds.seed == 42].set_index("model")
    np.testing.assert_allclose(base[keys], main.loc[base.index, ["mae_mean", "rmse_mean", "r2_mean", "p90"]])
    hits = pd.read_csv(SIX / "seed_thresholds.csv").set_index(["seed", "model"], verify_integrity=True)
    counts = [f"hits_{k}m" for k in (2, 5, 10, 20)]
    assert hits.index.equals(seeds.set_index(["seed", "model"]).sort_index().index)
    assert hits.n.eq(957).all() and (hits[counts] >= 0).all().all()
    assert (np.diff(hits[counts], axis=1) >= 0).all()
    np.testing.assert_array_equal(hits.hits_20m, 957 - seeds.set_index(["seed", "model"]).sort_index().over20)
    np.testing.assert_array_equal(hits.loc[42, counts], main.loc[hits.loc[42].index, counts])
