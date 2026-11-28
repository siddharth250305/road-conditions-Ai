"""Split conformal prediction sets (roadcond.conformal). NumPy only."""

import json
import math

import numpy as np
import pytest

from roadcond.conformal import (
    conformal_main,
    conformal_quantile,
    evaluate_sets,
    fit_thresholds,
    nonconformity,
    prediction_sets,
)
from roadcond.routing.probs import SplitProbs, save_probs

CLASSES = ["a", "b", "c", "d"]


def synthetic(n, seed, n_classes=4, sharpness=2.0):
    """Exchangeable (probs, labels): labels drawn from the probabilities themselves."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, n_classes)) * sharpness
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(n_classes, p=p) for p in probs])
    return probs, labels


def test_quantile_uses_finite_sample_correction():
    scores = np.arange(1, 11, dtype=float)  # n = 10
    assert conformal_quantile(scores, 0.1) == 10.0  # ceil(11 * 0.9) = 10
    assert conformal_quantile(scores, 0.05) == math.inf  # ceil(11 * 0.95) = 11 > n
    assert conformal_quantile(scores, 0.2) == 9.0  # ceil(11 * 0.8) = 9
    assert conformal_quantile(np.array([]), 0.1) == math.inf
    with pytest.raises(ValueError):
        conformal_quantile(scores, 0.0)


def test_aps_score_is_mass_at_or_above_each_class():
    p = np.array([[0.5, 0.3, 0.2]])
    np.testing.assert_allclose(nonconformity(p, "aps"), [[0.5, 0.8, 1.0]])
    np.testing.assert_allclose(nonconformity(p, "lac"), [[0.5, 0.7, 0.8]])
    with pytest.raises(ValueError):
        nonconformity(p, "nope")


@pytest.mark.parametrize("score", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_marginal_coverage_holds_on_exchangeable_data(score, alpha):
    pc, yc = synthetic(3000, seed=1)
    pt, yt = synthetic(20000, seed=2)
    sets = prediction_sets(pt, fit_thresholds(pc, yc, score, alpha, classwise=False), score)
    coverage = sets[np.arange(len(yt)), yt].mean()
    assert coverage >= 1 - alpha - 0.015


def test_classwise_coverage_holds_in_every_class():
    pc, yc = synthetic(4000, seed=3)
    pt, yt = synthetic(20000, seed=4)
    th = fit_thresholds(pc, yc, "lac", 0.1, classwise=True)
    sets = prediction_sets(pt, th, "lac")
    covered = sets[np.arange(len(yt)), yt]
    for c in range(len(CLASSES)):
        assert covered[yt == c].mean() >= 0.9 - 0.02


def test_smaller_alpha_gives_nested_larger_sets():
    pc, yc = synthetic(2000, seed=5)
    pt, _ = synthetic(2000, seed=6)
    loose = prediction_sets(pt, fit_thresholds(pc, yc, "aps", 0.2, False), "aps")
    tight = prediction_sets(pt, fit_thresholds(pc, yc, "aps", 0.05, False), "aps")
    assert np.all(tight[loose])  # every class kept at alpha 0.2 is kept at alpha 0.05


def test_escalation_counts_non_singleton_sets():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.7, 0.3]])
    labels = np.array([0, 1, 1, 1])  # top-1 wrong on rows 1 and 3
    sets = np.array([[True, False], [True, True], [False, True], [False, False]])
    out = evaluate_sets(sets, labels, probs, ["x", "y"])
    assert out["coverage"] == 0.75
    assert out["escalation"]["escalated_share"] == 0.5  # rows 1 (two classes) and 3 (empty)
    assert out["escalation"]["top1_errors"] == 2
    assert out["escalation"]["error_catch_rate"] == 1.0
    assert out["escalation"]["singleton_error_rate"] == 0.0


def test_main_writes_summary_files(tmp_path):
    splits = {}
    for split, seed in (("val", 7), ("test", 8)):
        p, y = synthetic(500, seed=seed)
        splits[split] = SplitProbs(
            image_ids=np.array([f"{split}/{i}.jpg" for i in range(len(y))]),
            labels=y,
            probs={"m": p},
        )
    path = tmp_path / "probs.npz"
    save_probs(path, CLASSES, 0, splits)
    out = tmp_path / "out"
    conformal_main(
        ["--run", f"{path}:m", "--alpha", "0.1", "--focus-class", "a", "--out", str(out)]
    )
    results = json.loads((out / "summary.json").read_text())
    assert results[0]["model"] == "m"
    assert len(results[0]["runs"]) == 4  # 2 scores x 1 alpha x (marginal, classwise)
    assert "| m | lac | 90% |" in (out / "summary.md").read_text()
