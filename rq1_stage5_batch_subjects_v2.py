#!/usr/bin/env python3
"""
RQ1 Stage 5 - Batch Replication Across Selected CodeFlaws Subjects
=================================================================

Runs the existing Stage 2 -> Stage 3 -> Stage 4 pipeline on a selected subset
of CodeFlaws subjects and aggregates SUBJECT-LEVEL results.

Important:
- Uses buggy program traces only.
- Does not compare buggy source with accepted source.
- Does not treat the many pairwise comparisons within one subject as independent.
- Stage 4 performs execution-label permutations within each subject.
- Stage 5 aggregates one effect value per subject.

Typical Windows command
-----------------------
python rq1_stage5_batch_subjects.py ^
  --codeflaws-root "C:/path/to/codeflaws/benchmark" ^
  --subjects-file "C:/.../rq1_eligible_subjects.txt" ^
  --stage2-script "C:/.../rq1_stage2_trace_consistency_windows.py" ^
  --stage3-script "C:/.../rq1_stage3_robust_baseline.py" ^
  --stage4-script "C:/.../rq1_stage4_permutation_validation.py" ^
  --gcc "C:/msys64/ucrt64/bin/gcc.exe" ^
  --gcov "C:/msys64/ucrt64/bin/gcov.exe" ^
  --offset 10 ^
  --limit 20 ^
  --permutations 2000 ^
  --seed 42

For a confirmatory set after a 10-subject pilot, use --offset 10 --limit 20.

Input subjects file
-------------------
One subject folder name per line, for example:
514-A-bug-17035949-17035964
71-A-bug-...
...

Outputs
-------
rq1_batch_output/
  stage2/<subject>/...                 # Stage 2-4 files for each subject
  21_batch_run_status.csv
  22_subject_level_effects.csv
  23_metric_across_subjects_summary.csv
  24_stage5_batch_summary.json

The across-subject summary includes:
- number of successful subjects
- median subject-level FAIL-minus-PASS-control effect
- number/proportion of subjects with positive effect
- exact one-sided sign-test p-value for a positive median direction

The sign test uses subjects, not within-subject pair rows, as the units.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


STRUCTURAL_METRICS = [
    "absolute_cosine_similarity",
    "absolute_profile_cosine",
    "changed_feature_jaccard",
    "top_10_overlap",
]

SIGNED_METRICS = [
    "signed_cosine_similarity",
    "sign_agreement",
    "normalized_l1_similarity",
]


def read_subjects(path: Path) -> List[str]:
    items = []
    seen = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        # Tolerate CSV-ish one-column lines.
        s = s.split(",")[0].strip()
        if s.lower() in {"subject", "subject_name"}:
            continue
        if s not in seen:
            seen.add(s)
            items.append(s)
    return items


def run_cmd(cmd: List[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        cp = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    return int(cp.returncode)


def binomial_upper_tail(k: int, n: int, p: float = 0.5) -> float:
    """P[X >= k] for X ~ Binomial(n,p), exact."""
    if n <= 0:
        return float("nan")
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return min(1.0, total)


def median(xs: List[float]) -> float:
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return float("nan")
    m = n // 2
    if n % 2:
        return float(ys[m])
    return float((ys[m - 1] + ys[m]) / 2.0)


def mean(xs: List[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codeflaws-root", required=True)
    ap.add_argument("--subjects-file", required=True)
    ap.add_argument("--stage2-script", required=True)
    ap.add_argument("--stage3-script", required=True)
    ap.add_argument("--stage4-script", required=True)
    ap.add_argument("--gcc", default="C:/msys64/ucrt64/bin/gcc.exe")
    ap.add_argument("--gcov", default="C:/msys64/ucrt64/bin/gcov.exe")
    ap.add_argument("--out-dir", default="rq1_batch_output")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument(
        "--offset", type=int, default=0,
        help="Skip this many subjects after optional shuffling, then apply --limit.",
    )
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument(
        "--shuffle",
        action="store_true",
        help="Randomize the eligible-subject list before applying --limit.",
    )
    args = ap.parse_args()

    root = Path(args.codeflaws_root).resolve()
    subjects_file = Path(args.subjects_file).resolve()
    stage2_script = Path(args.stage2_script).resolve()
    stage3_script = Path(args.stage3_script).resolve()
    stage4_script = Path(args.stage4_script).resolve()
    out_root = Path(args.out_dir).resolve()
    stage2_root = out_root / "stage2"
    logs_root = out_root / "logs"
    stage2_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)

    for p, label in [
        (root, "CodeFlaws root"),
        (subjects_file, "subjects file"),
        (stage2_script, "Stage 2 script"),
        (stage3_script, "Stage 3 script"),
        (stage4_script, "Stage 4 script"),
    ]:
        if not p.exists():
            raise SystemExit(f"{label} not found: {p}")

    subjects = read_subjects(subjects_file)
    if not subjects:
        raise SystemExit("No subjects found in subjects file.")

    if args.shuffle:
        rnd = random.Random(args.seed)
        rnd.shuffle(subjects)

    if args.offset < 0:
        raise SystemExit("--offset must be >= 0")

    available_before_window = len(subjects)
    subjects = subjects[args.offset:]

    if args.limit > 0:
        subjects = subjects[: args.limit]

    if not subjects:
        raise SystemExit(
            f"No subjects remain after applying --offset={args.offset} "
            f"to {available_before_window} eligible subjects."
        )

    print("=" * 80)
    print("RQ1 STAGE 5 - MULTI-SUBJECT REPLICATION")
    print("=" * 80)
    print(f"Subjects selected : {len(subjects)}")
    print(f"Offset skipped    : {args.offset}")
    print(f"Permutations each : {args.permutations}")
    print(f"Output root       : {out_root}")

    status_rows = []
    subject_effect_rows = []

    for idx, subject in enumerate(subjects, 1):
        print(f"\n[{idx}/{len(subjects)}] {subject}")
        subject_dir = root / subject
        subject_out = stage2_root / subject

        row = {
            "subject": subject,
            "subject_dir_exists": subject_dir.is_dir(),
            "stage2_rc": None,
            "stage3_rc": None,
            "stage4_rc": None,
            "final_status": "",
            "reason": "",
        }

        if not subject_dir.is_dir():
            row["final_status"] = "FAILED"
            row["reason"] = "subject_directory_not_found"
            status_rows.append(row)
            print("  FAILED: subject directory not found")
            continue

        # Stage 2
        cmd2 = [
            sys.executable, str(stage2_script),
            "--subject-dir", str(subject_dir),
            "--gcc", args.gcc,
            "--gcov", args.gcov,
            "--out-dir", str(stage2_root),
            "--timeout", str(args.timeout),
        ]
        rc2 = run_cmd(cmd2, logs_root / f"{subject}_stage2.log")
        row["stage2_rc"] = rc2
        if rc2 != 0:
            row["final_status"] = "FAILED"
            row["reason"] = "stage2_failed"
            status_rows.append(row)
            print("  FAILED at Stage 2")
            continue

        matrix_path = subject_out / "02_aligned_trace_feature_matrix.csv"
        if not matrix_path.exists():
            row["final_status"] = "FAILED"
            row["reason"] = "stage2_matrix_missing"
            status_rows.append(row)
            print("  FAILED: Stage 2 matrix missing")
            continue

        # Stage 3
        cmd3 = [
            sys.executable, str(stage3_script),
            "--stage2-dir", str(subject_out),
        ]
        rc3 = run_cmd(cmd3, logs_root / f"{subject}_stage3.log")
        row["stage3_rc"] = rc3
        if rc3 != 0:
            row["final_status"] = "FAILED"
            row["reason"] = "stage3_failed"
            status_rows.append(row)
            print("  FAILED at Stage 3")
            continue

        # Stage 4
        cmd4 = [
            sys.executable, str(stage4_script),
            "--stage2-dir", str(subject_out),
            "--permutations", str(args.permutations),
            "--seed", str(args.seed),
        ]
        rc4 = run_cmd(cmd4, logs_root / f"{subject}_stage4.log")
        row["stage4_rc"] = rc4
        if rc4 != 0:
            row["final_status"] = "FAILED"
            row["reason"] = "stage4_failed"
            status_rows.append(row)
            print("  FAILED at Stage 4")
            continue

        summary_path = subject_out / "20_stage4_summary.json"
        if not summary_path.exists():
            row["final_status"] = "FAILED"
            row["reason"] = "stage4_summary_missing"
            status_rows.append(row)
            print("  FAILED: Stage 4 summary missing")
            continue

        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for res in summary.get("results", []):
                subject_effect_rows.append({
                    "subject": subject,
                    "metric": res.get("metric"),
                    "observed_fail_median": res.get("observed_fail_median"),
                    "observed_pass_control_median": res.get("observed_pass_control_median"),
                    "observed_difference_fail_minus_pass":
                        res.get("observed_difference_fail_minus_pass"),
                    "permutation_upper_tail_p":
                        res.get("permutation_upper_tail_p"),
                    "BH_FDR_q_upper_tail":
                        res.get("BH_FDR_q_upper_tail"),
                    "observed_vs_null_sd_units":
                        res.get("observed_vs_null_sd_units"),
                    "pass_count": summary.get("pass_count"),
                    "fail_count": summary.get("fail_count"),
                    "trace_feature_count": summary.get("trace_feature_count"),
                })
        except Exception as exc:
            row["final_status"] = "FAILED"
            row["reason"] = f"stage4_summary_parse_error:{exc}"
            status_rows.append(row)
            print("  FAILED: could not parse Stage 4 summary")
            continue

        row["final_status"] = "SUCCESS"
        row["reason"] = ""
        status_rows.append(row)
        print("  SUCCESS")

    # ------------------------------------------------------------------
    # Write status and subject-level effects
    # ------------------------------------------------------------------
    status_path = out_root / "21_batch_run_status.csv"
    with status_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(status_rows[0].keys()) if status_rows else [])
        if status_rows:
            writer.writeheader()
            writer.writerows(status_rows)

    effects_path = out_root / "22_subject_level_effects.csv"
    if subject_effect_rows:
        with effects_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(subject_effect_rows[0].keys()))
            writer.writeheader()
            writer.writerows(subject_effect_rows)
    else:
        effects_path.write_text("", encoding="utf-8")

    # ------------------------------------------------------------------
    # Across-subject aggregation
    # ------------------------------------------------------------------
    metric_summary_rows = []
    successful_subjects = sorted({
        r["subject"] for r in status_rows if r["final_status"] == "SUCCESS"
    })

    all_metrics = sorted({
        r["metric"] for r in subject_effect_rows if r.get("metric")
    })

    for metric in all_metrics:
        rows = [r for r in subject_effect_rows if r["metric"] == metric]
        values = []
        for r in rows:
            try:
                x = float(r["observed_difference_fail_minus_pass"])
                if math.isfinite(x):
                    values.append(x)
            except Exception:
                pass
        
        eps = 1e-12
        positive = sum(x > eps for x in values)
        negative = sum(x < -eps for x in values)
        zero = len(values) - positive - negative
        # positive = sum(x > 0 for x in values)
        # negative = sum(x < 0 for x in values)
        # zero = sum(x == 0 for x in values)
        nonzero_n = positive + negative

        sign_p = (
            binomial_upper_tail(positive, nonzero_n, 0.5)
            if nonzero_n > 0 else float("nan")
        )

        metric_summary_rows.append({
            "metric": metric,
            "dimension":
                "WHERE/STRUCTURAL" if metric in STRUCTURAL_METRICS
                else "HOW/SIGNED" if metric in SIGNED_METRICS
                else "OTHER",
            "subjects_n": len(values),
            "positive_effect_subjects": positive,
            "negative_effect_subjects": negative,
            "zero_effect_subjects": zero,
            "positive_effect_proportion":
                positive / len(values) if values else float("nan"),
            "mean_subject_effect": mean(values),
            "median_subject_effect": median(values),
            "min_subject_effect": min(values) if values else float("nan"),
            "max_subject_effect": max(values) if values else float("nan"),
            "one_sided_exact_sign_test_p_positive":
                sign_p,
        })

    metric_summary_path = out_root / "23_metric_across_subjects_summary.csv"
    if metric_summary_rows:
        with metric_summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metric_summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metric_summary_rows)
    else:
        metric_summary_path.write_text("", encoding="utf-8")

    batch_summary = {
        "subject_offset": int(args.offset),
        "subjects_requested": len(subjects),
        "subjects_successful": len(successful_subjects),
        "successful_subjects": successful_subjects,
        "subjects_failed": len(subjects) - len(successful_subjects),
        "permutations_per_subject": args.permutations,
        "seed": args.seed,
        "unit_of_across_subject_inference": "CodeFlaws subject",
        "effect_definition": (
            "subject-level median FAIL-pair reproducibility minus "
            "subject-level median leave-one-out PASS-control reproducibility"
        ),
        "structural_metrics": STRUCTURAL_METRICS,
        "signed_metrics": SIGNED_METRICS,
        "across_subject_summary": metric_summary_rows,
        "interpretation_note": (
            "Do not claim a universal semantic-bug signature from one subject. "
            "Look for replication of positive structural effects across independent subjects."
        ),
    }

    summary_path = out_root / "24_stage5_batch_summary.json"
    summary_path.write_text(
        json.dumps(batch_summary, indent=2, allow_nan=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("BATCH COMPLETE")
    print("=" * 80)
    print(f"Successful subjects : {len(successful_subjects)}/{len(subjects)}")
    print(f"Run status          : {status_path}")
    print(f"Subject effects     : {effects_path}")
    print(f"Across-subject      : {metric_summary_path}")
    print(f"JSON summary        : {summary_path}")

    if metric_summary_rows:
        print("\nKey structural metrics:")
        for r in metric_summary_rows:
            if r["metric"] in STRUCTURAL_METRICS:
                print(
                    f"  {r['metric']}: median effect="
                    f"{r['median_subject_effect']:.6f}, "
                    f"positive={r['positive_effect_subjects']}/{r['subjects_n']}, "
                    f"sign-test p={r['one_sided_exact_sign_test_p_positive']:.6g}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
