#!/usr/bin/env python3
"""
RQ1 Stage 4 - Label-Permutation Validation of Behavioral Reproducibility
=======================================================================

This script validates the Stage 3 finding for ONE CodeFlaws buggy subject.

Question
--------
Are the behavioral-deviation profiles of actual FAIL executions more reproducible
than would be expected from a random partition of the same test executions?

Why permutation?
----------------
Pairwise similarity rows are not independent because each execution appears in
many pairs. Therefore this script does NOT treat the 300 FAIL pairs and 210 PASS
pairs as independent samples. Instead, it permutes the PASS/FAIL labels at the
EXECUTION level, preserves the original numbers of PASS and FAIL tests, rebuilds
the robust passing baseline for every permutation, and recomputes the whole
subject-level statistic.

Observed statistic for each metric:
    median(FAIL-pair similarity) - median(PASS-control-pair similarity)

For metrics where larger means "more reproducible", the primary permutation
p-value is the upper-tail probability that a random labeling produces a
difference at least as large as the observed difference.

A two-sided p-value is also reported.

Input
-----
Stage 2 directory containing:
    02_aligned_trace_feature_matrix.csv

No accepted program is used.
No fixed anomaly threshold is used.

Example
-------
python rq1_stage4_permutation_validation.py ^
  --stage2-dir "C:/.../rq1_stage2_output/514-A-bug-17035949-17035964" ^
  --permutations 2000 ^
  --seed 42

Outputs
-------
18_permutation_validation.csv
19_permutation_null_distribution.csv
20_stage4_summary.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


META_COLS = {
    "subject", "suite", "test_name", "expected_file", "status",
    "returncode", "trace_ok", "stderr",
}


def feature_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if c not in META_COLS]
    preferred = [c for c in cols if c.startswith("line_") or c.startswith("branch_")]
    cols = preferred if preferred else cols
    return sorted(cols, key=lambda x: (0 if x.startswith("line_") else 1, x))


def robust_center_scale(pass_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = np.median(pass_matrix, axis=0)
    mad = np.median(np.abs(pass_matrix - center), axis=0)

    q1 = np.quantile(pass_matrix, 0.25, axis=0)
    q3 = np.quantile(pass_matrix, 0.75, axis=0)
    iqr = q3 - q1

    ddof = 1 if pass_matrix.shape[0] > 1 else 0
    std = np.std(pass_matrix, axis=0, ddof=ddof)

    scale = np.ones_like(center, dtype=float)
    for j in range(len(center)):
        if mad[j] > 0:
            s = 1.4826 * mad[j]
        elif iqr[j] > 0:
            s = iqr[j] / 1.349
        elif std[j] > 0:
            s = std[j]
        else:
            s = 1.0

        if not np.isfinite(s) or s <= 0:
            s = 1.0
        scale[j] = s

    return center, scale


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def sign_agreement(a: np.ndarray, b: np.ndarray) -> float:
    mask = (a != 0) | (b != 0)
    if not np.any(mask):
        return 1.0
    return float(np.mean(np.sign(a[mask]) == np.sign(b[mask])))


def changed_feature_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    aa = a != 0
    bb = b != 0
    union = np.count_nonzero(aa | bb)
    if union == 0:
        return 1.0
    return float(np.count_nonzero(aa & bb) / union)


def normalized_l1_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.sum(np.abs(a)) + np.sum(np.abs(b)))
    if denom == 0.0:
        return 1.0
    s = 1.0 - float(np.sum(np.abs(a - b))) / denom
    return float(max(0.0, s))


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    if k == 0:
        return float("nan")
    ia = set(np.argsort(np.abs(a))[-k:].tolist())
    ib = set(np.argsort(np.abs(b))[-k:].tolist())
    return float(len(ia & ib) / k)


def metric_values(vectors: np.ndarray, top_k: int) -> Dict[str, np.ndarray]:
    vals = {
        "signed_cosine_similarity": [],
        "sign_agreement": [],
        "normalized_l1_similarity": [],
        "absolute_cosine_similarity": [],
        "absolute_profile_cosine": [],
        "changed_feature_jaccard": [],
        f"top_{top_k}_overlap": [],
    }

    for i, j in itertools.combinations(range(len(vectors)), 2):
        a = vectors[i]
        b = vectors[j]
        sc = safe_cosine(a, b)
        vals["signed_cosine_similarity"].append(sc)
        vals["sign_agreement"].append(sign_agreement(a, b))
        vals["normalized_l1_similarity"].append(normalized_l1_similarity(a, b))
        vals["absolute_cosine_similarity"].append(abs(sc) if np.isfinite(sc) else np.nan)
        vals["absolute_profile_cosine"].append(safe_cosine(np.abs(a), np.abs(b)))
        vals["changed_feature_jaccard"].append(changed_feature_jaccard(a, b))
        vals[f"top_{top_k}_overlap"].append(topk_overlap(a, b, top_k))

    return {k: np.asarray(v, dtype=float) for k, v in vals.items()}


def medians(metric_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    out = {}
    for k, v in metric_dict.items():
        finite = v[np.isfinite(v)]
        out[k] = float(np.median(finite)) if len(finite) else float("nan")
    return out


def compute_subject_statistics(
    matrix: np.ndarray,
    pass_idx: np.ndarray,
    fail_idx: np.ndarray,
    top_k: int,
) -> Dict[str, Dict[str, float]]:
    pass_matrix = matrix[pass_idx]
    fail_matrix = matrix[fail_idx]

    # FAIL vectors relative to a baseline formed from all PASS executions.
    center, scale = robust_center_scale(pass_matrix)
    fail_z = (fail_matrix - center) / scale
    fail_med = medians(metric_values(fail_z, top_k))

    # PASS controls: each PASS execution is evaluated against a baseline that
    # excludes itself.
    pass_control_z = []
    for local_i in range(len(pass_matrix)):
        other = np.delete(pass_matrix, local_i, axis=0)
        loo_center, loo_scale = robust_center_scale(other)
        z = (pass_matrix[local_i] - loo_center) / loo_scale
        pass_control_z.append(z)
    pass_control_z = np.asarray(pass_control_z)
    pass_med = medians(metric_values(pass_control_z, top_k))

    diff = {
        metric: float(fail_med[metric] - pass_med[metric])
        for metric in fail_med
    }
    return {
        "fail_median": fail_med,
        "pass_control_median": pass_med,
        "difference": diff,
    }


def bh_fdr(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = np.empty(n, dtype=float)

    running = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        running = min(running, val)
        q_ranked[i] = min(1.0, running)

    q = np.empty(n, dtype=float)
    q[order] = q_ranked
    return q.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    if args.permutations < 100:
        raise SystemExit("Use at least 100 permutations; 1000-5000 is preferable.")

    stage2_dir = Path(args.stage2_dir).resolve()
    path = stage2_dir / "02_aligned_trace_feature_matrix.csv"
    if not path.exists():
        raise SystemExit(f"Missing: {path}")

    df = pd.read_csv(path)
    feats = feature_columns(df)
    if not feats:
        raise SystemExit("No trace features found.")

    work = df[df["status"].isin(["PASS", "FAIL"])].copy().reset_index(drop=True)
    work[feats] = work[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    matrix = work[feats].to_numpy(dtype=float)

    actual_pass_idx = np.flatnonzero(work["status"].to_numpy() == "PASS")
    actual_fail_idx = np.flatnonzero(work["status"].to_numpy() == "FAIL")

    if len(actual_pass_idx) < 3:
        raise SystemExit("Need at least 3 PASS traces.")
    if len(actual_fail_idx) < 2:
        raise SystemExit("Need at least 2 FAIL traces.")

    subject = (
        str(work["subject"].dropna().iloc[0])
        if "subject" in work.columns and len(work["subject"].dropna())
        else stage2_dir.name
    )

    print("=" * 80)
    print("RQ1 STAGE 4 - EXECUTION-LABEL PERMUTATION VALIDATION")
    print("=" * 80)
    print(f"Subject      : {subject}")
    print(f"Executions   : {len(work)}")
    print(f"PASS / FAIL  : {len(actual_pass_idx)} / {len(actual_fail_idx)}")
    print(f"Features     : {len(feats)}")
    print(f"Permutations : {args.permutations}")
    print(f"Seed         : {args.seed}")

    observed = compute_subject_statistics(
        matrix, actual_pass_idx, actual_fail_idx, args.top_k
    )
    metrics = list(observed["difference"].keys())

    rng = np.random.default_rng(args.seed)
    n = len(work)
    n_pass = len(actual_pass_idx)

    null_rows = []
    null_by_metric = {m: [] for m in metrics}

    for b in range(args.permutations):
        perm = rng.permutation(n)
        pass_idx = np.sort(perm[:n_pass])
        fail_idx = np.sort(perm[n_pass:])

        stat = compute_subject_statistics(matrix, pass_idx, fail_idx, args.top_k)

        row = {"permutation": b + 1}
        for m in metrics:
            val = stat["difference"][m]
            row[m] = val
            null_by_metric[m].append(val)
        null_rows.append(row)

        if (b + 1) % max(100, args.permutations // 10) == 0:
            print(f"  completed {b + 1}/{args.permutations}")

    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(
        stage2_dir / "19_permutation_null_distribution.csv", index=False
    )

    result_rows = []
    upper_pvals = []

    for m in metrics:
        obs = observed["difference"][m]
        null = np.asarray(null_by_metric[m], dtype=float)
        null = null[np.isfinite(null)]

        # +1 correction prevents a zero Monte Carlo p-value.
        upper_p = (1 + np.count_nonzero(null >= obs)) / (1 + len(null))
        two_sided_p = (1 + np.count_nonzero(np.abs(null) >= abs(obs))) / (1 + len(null))

        null_mean = float(np.mean(null))
        null_median = float(np.median(null))
        null_sd = float(np.std(null, ddof=1)) if len(null) > 1 else float("nan")

        if null_sd > 0:
            standardized_effect = float((obs - null_mean) / null_sd)
        else:
            standardized_effect = float("nan")

        result_rows.append({
            "metric": m,
            "observed_fail_median": observed["fail_median"][m],
            "observed_pass_control_median": observed["pass_control_median"][m],
            "observed_difference_fail_minus_pass": obs,
            "null_mean_difference": null_mean,
            "null_median_difference": null_median,
            "null_sd_difference": null_sd,
            "permutation_upper_tail_p": float(upper_p),
            "permutation_two_sided_p": float(two_sided_p),
            "observed_vs_null_sd_units": standardized_effect,
            "permutations": int(args.permutations),
            "seed": int(args.seed),
        })
        upper_pvals.append(float(upper_p))

    qvals = bh_fdr(upper_pvals)
    for row, q in zip(result_rows, qvals):
        row["BH_FDR_q_upper_tail"] = q

    result_df = pd.DataFrame(result_rows)
    result_df.to_csv(
        stage2_dir / "18_permutation_validation.csv", index=False
    )

    summary = {
        "subject": subject,
        "execution_count": int(len(work)),
        "pass_count": int(len(actual_pass_idx)),
        "fail_count": int(len(actual_fail_idx)),
        "trace_feature_count": int(len(feats)),
        "permutations": int(args.permutations),
        "seed": int(args.seed),
        "statistic": (
            "median FAIL-pair reproducibility minus median leave-one-out "
            "PASS-control reproducibility"
        ),
        "permutation_unit": (
            "whole test execution labels; original PASS and FAIL counts are preserved"
        ),
        "important_note": (
            "Pairwise rows are not treated as independent observations. The complete "
            "subject-level statistic is recomputed after every execution-level label permutation."
        ),
        "primary_hypothesis": (
            "For a reproducibility metric, actual FAIL executions have a larger "
            "subject-level reproducibility statistic than random label partitions."
        ),
        "results": result_rows,
    }

    (stage2_dir / "20_stage4_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8"
    )

    print("\n" + "-" * 80)
    print("OBSERVED vs PERMUTED LABELS")
    print("-" * 80)
    print(
        result_df[
            [
                "metric",
                "observed_difference_fail_minus_pass",
                "permutation_upper_tail_p",
                "BH_FDR_q_upper_tail",
                "observed_vs_null_sd_units",
            ]
        ].to_string(index=False)
    )

    print("\nOutputs:")
    print(stage2_dir / "18_permutation_validation.csv")
    print(stage2_dir / "19_permutation_null_distribution.csv")
    print(stage2_dir / "20_stage4_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
