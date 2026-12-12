#!/usr/bin/env python3
"""
RQ1 Stage 3 - Robust Passing Baseline (Median + MAD) for CodeFlaws traces
=========================================================================

Purpose
-------
This script consumes Stage 2 output for ONE CodeFlaws buggy subject and asks:

  1. After accounting for normal PASS variability, how does each FAIL execution
     deviate from the PASS baseline?
  2. Are FAIL deviation profiles reproducible across different failing tests?
  3. Is that reproducibility stronger/different than ordinary variation among
     PASS executions?

Input
-----
A Stage 2 subject output directory containing:
    02_aligned_trace_feature_matrix.csv

Expected columns include:
    subject, suite, test_name, status, ... trace feature columns ...

No accepted program is used. No anomaly threshold is imposed.

Robust normalization
--------------------
For feature x:
    center(x) = median of PASS traces

Preferred scale:
    1.4826 * MAD(PASS)

If MAD is zero, a documented fallback is used:
    IQR / 1.349 -> sample std -> 1.0 for fully invariant count features

Normalized deviation:
    Z(t, x) = (Trace(t, x) - center(x)) / robust_scale(x)

The fallback avoids division by zero while preserving the fact that a one-count
change on a completely invariant PASS feature is meaningful.

Example on Windows
------------------
python rq1_stage3_robust_baseline.py ^
  --stage2-dir "C:/.../rq1_stage2_output/514-A-bug-17035949-17035964"

Outputs
-------
10_pass_robust_baseline_and_scale.csv
11_fail_robust_normalized_deviations.csv
12_fail_normalized_pair_similarity.csv
13_pass_leave_one_out_normalized_deviations.csv
14_pass_control_pair_similarity.csv
15_deviation_strength_by_test.csv
16_fail_vs_pass_control_comparison.csv
17_stage3_summary.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "This script requires numpy and pandas. Install them with:\n"
        "python -m pip install numpy pandas"
    ) from exc


META_COLS = {
    "subject", "suite", "test_name", "expected_file", "status",
    "returncode", "trace_ok", "stderr",
}


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------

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
    sa = set(np.flatnonzero(a != 0).tolist())
    sb = set(np.flatnonzero(b != 0).tolist())
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / len(sa | sb))


def normalized_l1_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.sum(np.abs(a)) + np.sum(np.abs(b)))
    if denom == 0.0:
        return 1.0
    value = 1.0 - float(np.sum(np.abs(a - b))) / denom
    return float(max(0.0, value))


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    if len(a) == 0:
        return float("nan")
    k = min(k, len(a))
    ia = set(np.argsort(np.abs(a))[-k:].tolist())
    ib = set(np.argsort(np.abs(b))[-k:].tolist())
    return float(len(ia & ib) / k)


def profile_metrics(a: np.ndarray, b: np.ndarray, top_k: int) -> Dict[str, float]:
    signed_cos = safe_cosine(a, b)
    return {
        # HOW: signed direction + magnitude relationship
        "signed_cosine_similarity": signed_cos,
        "sign_agreement": sign_agreement(a, b),
        "normalized_l1_similarity": normalized_l1_similarity(a, b),

        # WHERE / shape regardless of sign
        "absolute_cosine_similarity": abs(signed_cos)
            if not math.isnan(signed_cos) else float("nan"),
        "absolute_profile_cosine": safe_cosine(np.abs(a), np.abs(b)),
        "changed_feature_jaccard": changed_feature_jaccard(a, b),
        f"top_{top_k}_overlap": topk_overlap(a, b, top_k),
    }


def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta: positive means values in a tend to be larger than b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")

    gt = 0
    lt = 0
    for x in a:
        gt += int(np.sum(x > b))
        lt += int(np.sum(x < b))
    return float((gt - lt) / (len(a) * len(b)))


def summarize(values: pd.Series) -> Dict[str, float | int | None]:
    x = pd.to_numeric(values, errors="coerce").dropna()
    if len(x) == 0:
        return {
            "n": 0, "mean": None, "median": None,
            "q1": None, "q3": None, "min": None, "max": None,
        }
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "q1": float(x.quantile(0.25)),
        "q3": float(x.quantile(0.75)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


# ---------------------------------------------------------------------------
# Robust baseline
# ---------------------------------------------------------------------------

def robust_center_scale(pass_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Returns center, scale, and per-feature details.

    Preferred robust scale is 1.4826*MAD.
    Fallbacks are used only when MAD == 0:
      IQR/1.349 -> sample std -> 1.0.
    """
    center = np.median(pass_matrix, axis=0)
    abs_dev = np.abs(pass_matrix - center)
    mad = np.median(abs_dev, axis=0)

    q1 = np.quantile(pass_matrix, 0.25, axis=0)
    q3 = np.quantile(pass_matrix, 0.75, axis=0)
    iqr = q3 - q1

    ddof = 1 if pass_matrix.shape[0] > 1 else 0
    std = np.std(pass_matrix, axis=0, ddof=ddof)

    scale = np.empty_like(center, dtype=float)
    details = []

    for j in range(len(center)):
        if mad[j] > 0:
            s = 1.4826 * mad[j]
            source = "1.4826*MAD"
        elif iqr[j] > 0:
            s = iqr[j] / 1.349
            source = "IQR/1.349_fallback"
        elif std[j] > 0:
            s = std[j]
            source = "STD_fallback"
        else:
            # Trace features are execution counts. If PASS is perfectly invariant,
            # one execution-count unit is used as the reference scale.
            s = 1.0
            source = "unit_scale_invariant_pass"

        if not np.isfinite(s) or s <= 0:
            s = 1.0
            source = "unit_scale_safety_fallback"

        scale[j] = s
        details.append({
            "passing_median": float(center[j]),
            "passing_mad": float(mad[j]),
            "passing_q1": float(q1[j]),
            "passing_q3": float(q3[j]),
            "passing_iqr": float(iqr[j]),
            "passing_std": float(std[j]),
            "robust_scale": float(s),
            "scale_source": source,
        })

    return center, scale, details


def feature_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if c not in META_COLS]
    # Only retain numeric trace fields. Stage 2 features are line_* / branch_*.
    preferred = [c for c in cols if c.startswith("line_") or c.startswith("branch_")]
    cols = preferred if preferred else cols

    def key(x: str):
        return (0 if x.startswith("line_") else 1, x)

    return sorted(cols, key=key)


def vector(row: pd.Series, feature_cols: List[str]) -> np.ndarray:
    return row[feature_cols].astype(float).to_numpy()


def deviation_strength(z: np.ndarray) -> Dict[str, float | int]:
    absz = np.abs(z)
    return {
        "nonzero_features": int(np.count_nonzero(z)),
        "mean_abs_normalized_deviation": float(np.mean(absz)),
        "median_abs_normalized_deviation": float(np.median(absz)),
        "rms_normalized_deviation": float(np.sqrt(np.mean(z ** 2))),
        "max_abs_normalized_deviation": float(np.max(absz)),
        "l1_normalized_deviation": float(np.sum(absz)),
        "l2_normalized_deviation": float(np.linalg.norm(z)),
    }


def pairwise_similarity(
    items: List[Tuple[str, np.ndarray]],
    subject: str,
    top_k: int,
    label_a: str,
    label_b: str,
) -> pd.DataFrame:
    rows = []
    for (name_a, a), (name_b, b) in itertools.combinations(items, 2):
        rows.append({
            "subject": subject,
            label_a: name_a,
            label_b: name_b,
            **profile_metrics(a, b, top_k),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage2-dir",
        required=True,
        help="Stage 2 subject output directory containing 02_aligned_trace_feature_matrix.csv",
    )
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    stage2_dir = Path(args.stage2_dir).resolve()
    matrix_path = stage2_dir / "02_aligned_trace_feature_matrix.csv"

    if not matrix_path.exists():
        raise SystemExit(
            f"Missing Stage 2 matrix:\n{matrix_path}\n"
            "Run rq1_stage2_trace_consistency_windows.py first."
        )

    df = pd.read_csv(matrix_path)
    if "status" not in df.columns or "test_name" not in df.columns:
        raise SystemExit("Stage 2 matrix does not contain required status/test_name columns.")

    feats = feature_columns(df)
    if not feats:
        raise SystemExit("No trace feature columns found.")

    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    passes = df[df["status"] == "PASS"].copy().reset_index(drop=True)
    fails = df[df["status"] == "FAIL"].copy().reset_index(drop=True)

    if len(passes) < 3:
        raise SystemExit(
            "Stage 3 requires at least 3 PASS traces so leave-one-out PASS controls "
            "have at least 2 reference traces."
        )
    if len(fails) < 2:
        raise SystemExit("Stage 3 requires at least 2 FAIL traces.")

    subject = (
        str(df["subject"].dropna().iloc[0])
        if "subject" in df.columns and len(df["subject"].dropna())
        else stage2_dir.name
    )

    print("=" * 80)
    print("RQ1 STAGE 3 - ROBUST PASSING BASELINE")
    print("=" * 80)
    print(f"Subject        : {subject}")
    print(f"PASS traces    : {len(passes)}")
    print(f"FAIL traces    : {len(fails)}")
    print(f"Trace features : {len(feats)}")

    # ------------------------------------------------------------------
    # A) Full PASS baseline used to normalize all FAIL executions
    # ------------------------------------------------------------------
    pass_matrix = passes[feats].astype(float).to_numpy()
    center, scale, scale_details = robust_center_scale(pass_matrix)

    baseline_rows = []
    for feat, detail in zip(feats, scale_details):
        baseline_rows.append({"feature": feat, **detail})
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(
        stage2_dir / "10_pass_robust_baseline_and_scale.csv", index=False
    )

    fail_items: List[Tuple[str, np.ndarray]] = []
    fail_dev_rows = []
    strength_rows = []

    for _, row in fails.iterrows():
        raw = vector(row, feats)
        z = (raw - center) / scale
        name = str(row["test_name"])
        fail_items.append((name, z))

        rec = {
            "subject": subject,
            "test_name": name,
            "status": "FAIL",
        }
        rec.update({f: float(v) for f, v in zip(feats, z)})
        fail_dev_rows.append(rec)

        strength_rows.append({
            "subject": subject,
            "test_name": name,
            "status": "FAIL",
            "baseline_type": "all_PASS_robust_baseline",
            **deviation_strength(z),
        })

    fail_dev_df = pd.DataFrame(fail_dev_rows)
    fail_dev_df.to_csv(
        stage2_dir / "11_fail_robust_normalized_deviations.csv", index=False
    )

    fail_sim_df = pairwise_similarity(
        fail_items,
        subject,
        args.top_k,
        "fail_a",
        "fail_b",
    )
    fail_sim_df.to_csv(
        stage2_dir / "12_fail_normalized_pair_similarity.csv", index=False
    )

    # ------------------------------------------------------------------
    # B) Leave-one-out PASS controls
    #
    # For each PASS Pi, build a baseline using all OTHER PASS tests.
    # This avoids comparing a PASS test with a baseline that contains itself.
    # ------------------------------------------------------------------
    pass_control_items: List[Tuple[str, np.ndarray]] = []
    pass_control_rows = []

    for i, row in passes.iterrows():
        other_passes = passes.drop(index=i)
        other_matrix = other_passes[feats].astype(float).to_numpy()
        loo_center, loo_scale, _ = robust_center_scale(other_matrix)

        raw = vector(row, feats)
        z = (raw - loo_center) / loo_scale
        name = str(row["test_name"])
        pass_control_items.append((name, z))

        rec = {
            "subject": subject,
            "test_name": name,
            "status": "PASS_CONTROL",
        }
        rec.update({f: float(v) for f, v in zip(feats, z)})
        pass_control_rows.append(rec)

        strength_rows.append({
            "subject": subject,
            "test_name": name,
            "status": "PASS_CONTROL",
            "baseline_type": "leave_one_out_PASS_robust_baseline",
            **deviation_strength(z),
        })

    pass_control_df = pd.DataFrame(pass_control_rows)
    pass_control_df.to_csv(
        stage2_dir / "13_pass_leave_one_out_normalized_deviations.csv", index=False
    )

    pass_sim_df = pairwise_similarity(
        pass_control_items,
        subject,
        args.top_k,
        "pass_a",
        "pass_b",
    )
    pass_sim_df.to_csv(
        stage2_dir / "14_pass_control_pair_similarity.csv", index=False
    )

    strength_df = pd.DataFrame(strength_rows)
    strength_df.to_csv(
        stage2_dir / "15_deviation_strength_by_test.csv", index=False
    )

    # ------------------------------------------------------------------
    # C) Compare FAIL patterns with PASS-control patterns without thresholds.
    # ------------------------------------------------------------------
    metric_cols = [
        "signed_cosine_similarity",
        "sign_agreement",
        "normalized_l1_similarity",
        "absolute_cosine_similarity",
        "absolute_profile_cosine",
        "changed_feature_jaccard",
        f"top_{args.top_k}_overlap",
    ]

    comparison_rows = []
    for metric in metric_cols:
        fv = pd.to_numeric(fail_sim_df.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
        pv = pd.to_numeric(pass_sim_df.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()

        comparison_rows.append({
            "comparison_type": "pairwise_reproducibility",
            "metric": metric,
            "fail_n": int(len(fv)),
            "fail_mean": float(fv.mean()) if len(fv) else None,
            "fail_median": float(fv.median()) if len(fv) else None,
            "pass_control_n": int(len(pv)),
            "pass_control_mean": float(pv.mean()) if len(pv) else None,
            "pass_control_median": float(pv.median()) if len(pv) else None,
            "median_difference_fail_minus_pass":
                float(fv.median() - pv.median()) if len(fv) and len(pv) else None,
            "cliffs_delta_fail_vs_pass":
                cliff_delta(fv.to_numpy(), pv.to_numpy()) if len(fv) and len(pv) else None,
        })

    strength_metrics = [
        "mean_abs_normalized_deviation",
        "median_abs_normalized_deviation",
        "rms_normalized_deviation",
        "max_abs_normalized_deviation",
        "l1_normalized_deviation",
        "l2_normalized_deviation",
        "nonzero_features",
    ]

    fail_strength = strength_df[strength_df["status"] == "FAIL"]
    pass_strength = strength_df[strength_df["status"] == "PASS_CONTROL"]

    for metric in strength_metrics:
        fv = pd.to_numeric(fail_strength[metric], errors="coerce").dropna()
        pv = pd.to_numeric(pass_strength[metric], errors="coerce").dropna()
        comparison_rows.append({
            "comparison_type": "deviation_strength",
            "metric": metric,
            "fail_n": int(len(fv)),
            "fail_mean": float(fv.mean()) if len(fv) else None,
            "fail_median": float(fv.median()) if len(fv) else None,
            "pass_control_n": int(len(pv)),
            "pass_control_mean": float(pv.mean()) if len(pv) else None,
            "pass_control_median": float(pv.median()) if len(pv) else None,
            "median_difference_fail_minus_pass":
                float(fv.median() - pv.median()) if len(fv) and len(pv) else None,
            "cliffs_delta_fail_vs_pass":
                cliff_delta(fv.to_numpy(), pv.to_numpy()) if len(fv) and len(pv) else None,
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(
        stage2_dir / "16_fail_vs_pass_control_comparison.csv", index=False
    )

    # ------------------------------------------------------------------
    # D) JSON summary
    # ------------------------------------------------------------------
    scale_source_counts = (
        baseline_df["scale_source"].value_counts(dropna=False).to_dict()
    )

    fail_metric_summary = {
        c: summarize(fail_sim_df[c])
        for c in metric_cols if c in fail_sim_df.columns
    }
    pass_metric_summary = {
        c: summarize(pass_sim_df[c])
        for c in metric_cols if c in pass_sim_df.columns
    }

    fail_strength_summary = {
        c: summarize(fail_strength[c])
        for c in strength_metrics
    }
    pass_strength_summary = {
        c: summarize(pass_strength[c])
        for c in strength_metrics
    }

    summary = {
        "subject": subject,
        "pass_traces": int(len(passes)),
        "fail_traces": int(len(fails)),
        "trace_feature_count": int(len(feats)),
        "normalization": {
            "center": "feature-wise PASS median",
            "preferred_scale": "1.4826 * PASS MAD",
            "zero_mad_fallback_order": [
                "IQR/1.349",
                "sample standard deviation",
                "unit scale for fully invariant PASS count feature",
            ],
            "scale_source_counts": {
                str(k): int(v) for k, v in scale_source_counts.items()
            },
            "note": (
                "No fixed anomaly threshold is used. Normalized deviations and "
                "their distributions are reported directly."
            ),
        },
        "fail_pairwise_reproducibility": {
            "pair_count": int(len(fail_sim_df)),
            "metrics": fail_metric_summary,
        },
        "pass_leave_one_out_control_reproducibility": {
            "pair_count": int(len(pass_sim_df)),
            "metrics": pass_metric_summary,
        },
        "deviation_strength": {
            "FAIL": fail_strength_summary,
            "PASS_CONTROL": pass_strength_summary,
        },
        "interpretation_dimensions": {
            "WHERE": [
                "changed_feature_jaccard",
                f"top_{args.top_k}_overlap",
                "absolute_profile_cosine",
            ],
            "HOW": [
                "signed_cosine_similarity",
                "sign_agreement",
                "normalized_l1_similarity",
            ],
            "WHY_CONTROL_EXISTS": (
                "PASS_CONTROL uses a leave-one-out PASS baseline so ordinary "
                "input-dependent passing variability can be compared against FAIL "
                "deviation without including the evaluated PASS trace in its own baseline."
            ),
        },
    }

    (stage2_dir / "17_stage3_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True),
        encoding="utf-8",
    )

    # Console summary
    print("\n" + "-" * 80)
    print("FAIL NORMALIZED DEVIATION REPRODUCIBILITY")
    print("-" * 80)
    for c in metric_cols:
        if c not in fail_sim_df.columns:
            continue
        s = summarize(fail_sim_df[c])
        if s["median"] is not None:
            print(
                f"{c:31s} median={s['median']:.6f} "
                f"mean={s['mean']:.6f} n={s['n']}"
            )

    print("\n" + "-" * 80)
    print("FAIL vs PASS-CONTROL DEVIATION STRENGTH")
    print("-" * 80)
    for c in [
        "mean_abs_normalized_deviation",
        "rms_normalized_deviation",
        "l2_normalized_deviation",
    ]:
        fs = summarize(fail_strength[c])
        ps = summarize(pass_strength[c])
        delta = cliff_delta(
            pd.to_numeric(fail_strength[c], errors="coerce").dropna().to_numpy(),
            pd.to_numeric(pass_strength[c], errors="coerce").dropna().to_numpy(),
        )
        print(
            f"{c:31s} FAIL median={fs['median']:.6f} | "
            f"PASS-control median={ps['median']:.6f} | "
            f"Cliff delta={delta:.6f}"
        )

    print("\nOutputs written to:")
    print(stage2_dir)
    print("\nInspect these first:")
    print("  10_pass_robust_baseline_and_scale.csv")
    print("  12_fail_normalized_pair_similarity.csv")
    print("  16_fail_vs_pass_control_comparison.csv")
    print("  17_stage3_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
