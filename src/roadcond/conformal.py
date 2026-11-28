"""Split conformal prediction sets on saved class probabilities. NumPy only.

Turns any model's probabilities into prediction sets with a coverage guarantee: if
calibration and test images are exchangeable, the true class is in the set for at least
1 - alpha of test images. Calibrate on val, judge on test (the same split rule as
calibration.py).

Two scores:
    lac  1 - p(true class); sets are every class with p >= 1 - qhat (smallest sets on average)
    aps  probability mass of all classes ranked at or above the true class (adapts set size
         to how spread out the probabilities are)

Class-conditional ("Mondrian") calibration fits one threshold per true class, so coverage
holds within each class, including the safety-critical one, not just on average.

A set with exactly one class is a confident answer; an empty set or a set with two or more
classes is the model saying it is unsure, which the summary treats as a fallback (escalate
to review). That gives a second way to decide escalation, next to the threshold policy.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from roadcond.routing.probs import load_probs

SCORES = ("lac", "aps")
DEFAULT_ALPHAS = (0.10, 0.05)
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"


def _check_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2:
        raise ValueError(f"Need probs (N, C), got shape {probs.shape}")
    return probs


def nonconformity(probs: np.ndarray, score: str) -> np.ndarray:
    """(N, C) score of every class for every image; lower means more plausible."""
    probs = _check_probs(probs)
    if score == "lac":
        return 1.0 - probs
    if score == "aps":
        order = np.argsort(-probs, axis=1, kind="stable")
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        out = np.empty_like(probs)
        np.put_along_axis(out, order, cum, axis=1)
        return out
    raise ValueError(f"Unknown score {score!r}, expected one of {SCORES}")


def true_class_scores(probs: np.ndarray, labels: np.ndarray, score: str) -> np.ndarray:
    labels = np.asarray(labels)
    s = nonconformity(probs, score)
    if labels.shape != s.shape[:1]:
        raise ValueError(f"Need labels ({s.shape[0]},), got {labels.shape}")
    return s[np.arange(len(labels)), labels]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) quantile; inf when there are too few scores."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def fit_thresholds(
    probs: np.ndarray, labels: np.ndarray, score: str, alpha: float, classwise: bool
) -> np.ndarray:
    """(C,) threshold per candidate class; all equal unless classwise."""
    probs = _check_probs(probs)
    labels = np.asarray(labels)
    s = true_class_scores(probs, labels, score)
    n_classes = probs.shape[1]
    if not classwise:
        return np.full(n_classes, conformal_quantile(s, alpha))
    return np.array([conformal_quantile(s[labels == c], alpha) for c in range(n_classes)])


def prediction_sets(probs: np.ndarray, thresholds: np.ndarray, score: str) -> np.ndarray:
    """(N, C) bool: class k is in the set when its score is at most threshold k."""
    return nonconformity(probs, score) <= np.asarray(thresholds)[None, :]


def evaluate_sets(
    sets: np.ndarray, labels: np.ndarray, probs: np.ndarray, classes: list[str]
) -> dict[str, Any]:
    """Coverage, set sizes and what happens if every non-singleton set is escalated."""
    labels = np.asarray(labels)
    n = len(labels)
    covered = sets[np.arange(n), labels]
    size = sets.sum(axis=1)
    top1_wrong = np.argmax(probs, axis=1) != labels
    escalate = size != 1
    n_err = int(top1_wrong.sum())
    caught = int((top1_wrong & escalate).sum())
    return {
        "n_images": n,
        "coverage": float(covered.mean()),
        "mean_set_size": float(size.mean()),
        "singleton_share": float((size == 1).mean()),
        "empty_share": float((size == 0).mean()),
        "set_size_counts": {str(k): int((size == k).sum()) for k in range(sets.shape[1] + 1)},
        "coverage_by_class": {
            c: float(covered[labels == i].mean()) if (labels == i).any() else None
            for i, c in enumerate(classes)
        },
        "mean_set_size_by_class": {
            c: float(size[labels == i].mean()) if (labels == i).any() else None
            for i, c in enumerate(classes)
        },
        "escalation": {
            "rule": "escalate when the set is empty or has two or more classes",
            "escalated_share": float(escalate.mean()),
            "top1_errors": n_err,
            "top1_errors_escalated": caught,
            "error_catch_rate": caught / n_err if n_err else None,
            "singleton_error_rate": (
                float(top1_wrong[~escalate].mean()) if (~escalate).any() else None
            ),
        },
    }


def run_conformal(
    probs_path: str | Path, model: str, alphas: tuple[float, ...] = DEFAULT_ALPHAS
) -> dict[str, Any]:
    """Every score x alpha x (marginal, classwise) on one model: calibrate on val, test on test."""
    pf = load_probs(probs_path)
    if model not in pf.models:
        raise ValueError(f"{probs_path}: no model {model!r}, have {pf.models}")
    val, test = pf.splits["val"], pf.splits["test"]
    pv, pt = val.probs[model], test.probs[model]
    runs = []
    for score in SCORES:
        for alpha in alphas:
            for classwise in (False, True):
                th = fit_thresholds(pv, val.labels, score, alpha, classwise)
                sets = prediction_sets(pt, th, score)
                runs.append(
                    {
                        "score": score,
                        "alpha": alpha,
                        "target_coverage": 1.0 - alpha,
                        "classwise": classwise,
                        "thresholds": {c: float(t) for c, t in zip(pf.classes, th, strict=True)},
                        "test": evaluate_sets(sets, test.labels, pt, pf.classes),
                    }
                )
    return {
        "probs_file": str(probs_path),
        "model": model,
        "seed": pf.seed,
        "classes": pf.classes,
        "calibrated_on": f"val ({len(val.labels)} images)",
        "evaluated_on": f"test ({len(test.labels)} images)",
        "top1_accuracy_test": float((np.argmax(pt, axis=1) == test.labels).mean()),
        "runs": runs,
    }


def summary_markdown(results: list[dict[str, Any]], focus_class: str) -> str:
    lines = [
        "# Conformal prediction sets (calibrated on val, evaluated on test)",
        "",
        "Escalate = empty set or two or more classes. Catch = share of top-1 errors escalated.",
        "",
        f"| model | score | target | classwise | coverage | {focus_class} coverage "
        "| mean size | escalated | catch |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for res in results:
        for r in res["runs"]:
            t = r["test"]
            fc = t["coverage_by_class"].get(focus_class)
            catch = t["escalation"]["error_catch_rate"]
            lines.append(
                f"| {res['model']} | {r['score']} | {r['target_coverage']:.0%} "
                f"| {'yes' if r['classwise'] else 'no'} | {t['coverage']:.3f} "
                f"| {fc:.3f} | {t['mean_set_size']:.2f} "
                f"| {t['escalation']['escalated_share']:.1%} "
                f"| {catch:.1%} |"
            )
    return "\n".join(lines) + "\n"


def conformal_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run",
        action="append",
        metavar="PROBS.npz:MODEL",
        help="probabilities file and model name; repeat for several models",
    )
    ap.add_argument("--alpha", type=float, action="append")
    ap.add_argument("--focus-class", default="ice")
    ap.add_argument("--out", default="artifacts/conformal")
    args = ap.parse_args(argv)
    run_specs = args.run or [
        "artifacts/results/baseline_probs.npz:random_forest",
        "artifacts/results/cnn_probs.npz:resnet50",
    ]
    alphas = tuple(args.alpha) if args.alpha else DEFAULT_ALPHAS
    results = []
    for spec in run_specs:
        path, _, model = spec.rpartition(":")
        results.append(run_conformal(path, model, alphas))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / SUMMARY_JSON).write_text(json.dumps(results, indent=2))
    md = summary_markdown(results, args.focus_class)
    (out / SUMMARY_MD).write_text(md)
    print(md)
