"""Standard QA evaluation metrics (EM, F1, Subspan Match) and paired bootstrap significance tests."""

from __future__ import annotations

import collections
import re
import string
from typing import Iterable, List, Sequence, Tuple, Union
import numpy as np


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace (official HotpotQA/SQuAD protocol)."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def extract_concise_prediction(raw_pred: str) -> str:
    """Clean generation artifacts (e.g., leading 'Answer:' prefix or trailing explanations after newline)."""
    text = raw_pred.strip()
    for prefix in ("Final Answer:", "Answer:", "The answer is:", "The answer is", "Short Answer:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()
    if "\n" in text:
        first_line = text.split("\n", 1)[0].strip()
        if first_line:
            text = first_line
    return text.rstrip(".").strip()


def exact_match_single(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(extract_concise_prediction(prediction))
    norm_gt = normalize_answer(ground_truth)
    return float(norm_pred == norm_gt)


def f1_score_single(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    norm_pred = normalize_answer(extract_concise_prediction(prediction))
    norm_gt = normalize_answer(ground_truth)

    if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0, 0.0, 0.0
    if norm_gt in ("yes", "no", "noanswer") and norm_pred != norm_gt:
        return 0.0, 0.0, 0.0

    pred_tokens = norm_pred.split()
    gt_tokens = norm_gt.split()
    common = collections.Counter(pred_tokens) & collections.Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def subspan_match_single(prediction: str, ground_truth: str) -> float:
    """Token-boundary-safe subspan containment metric widely used in RAG evaluation (Liu et al., TACL 2024)."""
    norm_pred = normalize_answer(extract_concise_prediction(prediction))
    norm_gt = normalize_answer(ground_truth)
    if not norm_gt:
        return 0.0
    if norm_gt in ("yes", "no"):
        return float(norm_pred.split()[:1] == [norm_gt] or norm_pred == norm_gt)
    pattern = r"(?:^|\s)" + re.escape(norm_gt) + r"(?:$|\s)"
    return float(bool(re.search(pattern, norm_pred)))


def evaluate_prediction(
    prediction: str, ground_truths: Union[str, Sequence[str]]
) -> dict[str, float]:
    """Evaluate a prediction against one or multiple valid ground-truth aliases."""
    if isinstance(ground_truths, str):
        gts = [ground_truths]
    else:
        gts = [g for g in ground_truths if isinstance(g, str) and g.strip()]
    if not gts:
        return {"em": 0.0, "f1": 0.0, "prec": 0.0, "rec": 0.0, "sub_em": 0.0}

    best_em = max(exact_match_single(prediction, gt) for gt in gts)
    best_sub = max(subspan_match_single(prediction, gt) for gt in gts)
    best_f1_tuple = max((f1_score_single(prediction, gt) for gt in gts), key=lambda x: x[0])
    return {
        "em": best_em * 100.0,
        "f1": best_f1_tuple[0] * 100.0,
        "prec": best_f1_tuple[1] * 100.0,
        "rec": best_f1_tuple[2] * 100.0,
        "sub_em": best_sub * 100.0,
    }


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap significance test comparing system A vs baseline B."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape, "Score arrays must have identical length"
    n = len(arr_a)
    rng = np.random.default_rng(seed)
    diffs = arr_a - arr_b
    obs_diff = float(np.mean(diffs))

    idx = rng.integers(0, n, size=(n_bootstraps, n))
    boot_diffs = np.mean(diffs[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    # One-sided & two-sided p-value under null hypothesis E[A - B] = 0
    centered = boot_diffs - obs_diff
    p_two_sided = float(np.mean(np.abs(centered) >= np.abs(obs_diff)))
    p_one_sided = float(np.mean(backups := (boot_diffs <= 0.0)) if obs_diff > 0 else np.mean(boot_diffs >= 0.0))
    return {
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "diff": obs_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_two_sided": p_two_sided,
        "p_one_sided": p_one_sided,
    }
