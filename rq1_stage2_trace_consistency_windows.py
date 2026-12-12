#!/usr/bin/env python3
"""
RQ1 Stage 2 (Windows / CodeFlaws / BUGGY program only)
======================================================

Goal
----
For ONE CodeFlaws subject:
  1. Compile ONLY the buggy C program with GCC gcov instrumentation.
  2. Execute all repair + held-out tests independently.
  3. Build one concrete execution-trace vector per test from:
       - source-line execution counts
       - branch execution counts (when gcov reports them)
  4. Automatically identify PASS/FAIL by comparing buggy output with the
     CodeFlaws expected-output file.
  5. Compare two independent pass-fail deviations:
       D1 = Trace(F1) - Trace(P1)
       D2 = Trace(F2) - Trace(P2)
  6. Build a feature-wise median PASS baseline and compare all FAIL deviations:
       D(Fi) = Trace(Fi) - Median(Trace(PASS tests))

No accepted source program is compiled or executed.
No anomaly-class threshold is used.

Example (MSYS2 UCRT64 on Windows):
    python rq1_stage2_trace_consistency_windows.py ^
      --subject-dir "C:/.../codeflaws/benchmark/71-A-bug-123-456" ^
      --gcc "C:/msys64/ucrt64/bin/gcc.exe" ^
      --gcov "C:/msys64/ucrt64/bin/gcov.exe"

In a bash-like MSYS2 shell use backslashes instead of ^ for line continuation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "This script requires numpy and pandas. Install them with: "
        "python -m pip install numpy pandas"
    ) from exc


# ---------------------------------------------------------------------------
# CodeFlaws discovery helpers
# ---------------------------------------------------------------------------

def normalize_output(raw: bytes) -> List[str]:
    """Whitespace-insensitive token comparison, robust for strings/numbers."""
    text = raw.decode(errors="replace")
    return text.split()


def outputs_equal(actual: bytes, expected: bytes) -> bool:
    return actual == expected
    # return normalize_output(actual) == normalize_output(expected)


def find_buggy_source(subject_dir: Path) -> Path:
    """
    Subject folder: <contest>-<problem>-bug-<buggyid>-<acceptedid>
    Buggy source:   <contest>-<problem>-<buggyid>.c
    """
    name = subject_dir.name
    m = re.match(r"^(.+)-bug-([^-]+)-([^-]+)$", name)
    if m:
        prefix, buggy_id, _accepted_id = m.groups()
        exact = subject_dir / f"{prefix}-{buggy_id}.c"
        if exact.exists():
            return exact

    # Conservative fallback: C files excluding obvious accepted candidates is
    # unsafe because we must never accidentally analyze accepted code.
    # Therefore require an exact filename derivable from the subject name.
    raise FileNotFoundError(
        f"Could not identify buggy source from subject folder name: {name}. "
        "Expected <contest>-<problem>-bug-<buggyid>-<acceptedid>."
    )


def output_for_input(inp: Path) -> Optional[Path]:
    name = inp.name
    if name.startswith("heldout-input"):
        suffix = name[len("heldout-input"):]
        out = inp.with_name("heldout-output" + suffix)
    elif name.startswith("input"):
        suffix = name[len("input"):]
        out = inp.with_name("output" + suffix)
    else:
        return None
    return out if out.exists() else None


def discover_tests(subject_dir: Path) -> List[Tuple[str, Path, Path]]:
    pairs: List[Tuple[str, Path, Path]] = []
    for p in subject_dir.iterdir():
        if not p.is_file():
            continue
        n = p.name
        if n.startswith("heldout-input"):
            out = output_for_input(p)
            if out:
                pairs.append(("heldout", p, out))
        elif n.startswith("input"):
            out = output_for_input(p)
            if out:
                pairs.append(("repair", p, out))

    def natural_key(item):
        suite, inp, _ = item
        parts = re.split(r"(\d+)", inp.name)
        key = [int(x) if x.isdigit() else x.lower() for x in parts]
        return (0 if suite == "repair" else 1, key)

    return sorted(pairs, key=natural_key)


# ---------------------------------------------------------------------------
# Compile and gcov collection
# ---------------------------------------------------------------------------

def run_cmd(cmd: List[str], cwd: Path, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
        text=False,
    )


def is_windows_pe(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            if f.read(2) != b"MZ":
                return False
            f.seek(0x3C)
            offset_bytes = f.read(4)
            if len(offset_bytes) != 4:
                return False
            offset = int.from_bytes(offset_bytes, "little")
            f.seek(offset)
            return f.read(4) == b"PE\0\0"
    except OSError:
        return False


def compile_buggy_with_coverage(
    source: Path,
    build_dir: Path,
    gcc: str,
) -> Tuple[Path, str, List[dict]]:
    """Compile source in build_dir so gcov paths stay predictable."""
    build_dir.mkdir(parents=True, exist_ok=True)

    # Copy ONLY buggy source into the build directory. This keeps gcov filenames
    # simple and guarantees the accepted source is never used.
    local_source = build_dir / "buggy.c"
    shutil.copy2(source, local_source)

    attempts = []
    exe = build_dir / "buggy_trace.exe"

    for dialect in ("gnu11", "gnu99", "gnu89"):
        for f in build_dir.glob("*.gcno"):
            f.unlink(missing_ok=True)
        for f in build_dir.glob("*.gcda"):
            f.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)

        obj = build_dir / "buggy.o"
        obj.unlink(missing_ok=True)

        compile_cmd = [
            gcc,
            f"-std={dialect}",
            "-O0",
            "-g",
            "-fprofile-arcs",
            "-ftest-coverage",
            "-fno-inline",
            "-c",
            str(local_source),
            "-o",
            str(obj),
        ]
        link_cmd = [
            gcc,
            str(obj),
            "-fprofile-arcs",
            "-ftest-coverage",
            "-o",
            str(exe),
            "-lm",
        ]
        try:
            cp1 = run_cmd(compile_cmd, cwd=build_dir, timeout=90)
            c_stderr = cp1.stderr.decode(errors="replace")
            c_stdout = cp1.stdout.decode(errors="replace")

            if cp1.returncode == 0:
                cp2 = run_cmd(link_cmd, cwd=build_dir, timeout=90)
                l_stderr = cp2.stderr.decode(errors="replace")
                l_stdout = cp2.stdout.decode(errors="replace")
                rc = cp2.returncode
            else:
                l_stderr = ""
                l_stdout = ""
                rc = cp1.returncode

            ok = (
                cp1.returncode == 0
                and rc == 0
                and exe.exists()
                and is_windows_pe(exe)
                and (build_dir / "buggy.gcno").exists()
            )
            attempts.append({
                "dialect": dialect,
                "returncode": rc,
                "success": ok,
                "stdout": (c_stdout + "\n" + l_stdout)[-4000:],
                "stderr": (c_stderr + "\n" + l_stderr)[-4000:],
                "compile_command": compile_cmd,
                "link_command": link_cmd,
            })
            if ok:
                return exe, dialect, attempts
        except (OSError, subprocess.TimeoutExpired) as exc:
            attempts.append({
                "dialect": dialect,
                "returncode": None,
                "success": False,
                "stdout": "",
                "stderr": repr(exc),
                "compile_command": compile_cmd,
                "link_command": link_cmd,
            })

    last = attempts[-1]["stderr"] if attempts else "No compiler attempt was made."
    raise RuntimeError(f"All coverage compile strategies failed. Last error:\n{last}")


def clear_coverage_runtime_data(build_dir: Path) -> None:
    for p in build_dir.rglob("*.gcda"):
        p.unlink(missing_ok=True)
    for p in build_dir.glob("*.gcov"):
        p.unlink(missing_ok=True)


def parse_gcov_text(text: str) -> Dict[str, float]:
    """
    Parse gcov -b -c textual output.

    Features:
      line_<lineNo>          = execution count
      branch_<lineNo>_<idx>  = branch execution count

    Non-code lines are omitted. Reachable but unexecuted code (#####/=====) is 0.
    """
    features: Dict[str, float] = {}
    current_line: Optional[int] = None

    line_re = re.compile(r"^\s*([^:]+):\s*(\d+):")
    branch_re = re.compile(r"^\s*branch\s+(\d+)\s+(.*)$")

    for raw in text.splitlines():
        lm = line_re.match(raw)
        if lm:
            count_token = lm.group(1).strip()
            line_no = int(lm.group(2))
            current_line = line_no

            # '-' is not executable source. Everything else is executable or a
            # gcov marker for zero execution.
            if count_token == "-":
                continue

            if count_token in {"#####", "=====", "$$$$$", "%%%%%"}:
                count = 0.0
            else:
                # gcov may append '*' to some counts.
                cleaned = count_token.replace("*", "").replace(",", "")
                try:
                    count = float(cleaned)
                except ValueError:
                    continue
            features[f"line_{line_no}"] = count
            continue

        bm = branch_re.match(raw)
        if bm and current_line is not None:
            branch_idx = int(bm.group(1))
            rest = bm.group(2).strip().lower()
            count = 0.0
            # With -c gcov normally reports: "taken N" or "never executed".
            tm = re.search(r"taken\s+(-?\d+)", rest)
            if tm:
                count = float(tm.group(1))
            elif "never executed" in rest:
                count = 0.0
            else:
                # Ignore percentages if a tool version did not honor -c.
                pm = re.search(r"taken\s+([0-9.]+)%", rest)
                if pm:
                    count = float(pm.group(1)) / 100.0
                else:
                    continue
            features[f"branch_{current_line}_{branch_idx}"] = count

    return features


def collect_gcov_features(
    build_dir: Path,
    gcov: str,
) -> Tuple[Dict[str, float], str, str]:
    """Run gcov from the same build directory used for compilation."""
    # Because we copied the source as buggy.c and compiled in build_dir, this
    # invocation can reliably find buggy.gcno/buggy.gcda on GCC variants that
    # use the source stem. Some GCC versions prefix files with the executable
    # stem, so we also try -o with explicit discovered .gcda/.gcno location.
    commands = [
        [gcov, "-b", "-c", "-t", "buggy.c"],
        [gcov, "-b", "-c", "-t", "-o", str(build_dir), "buggy.c"],
    ]

    logs = []
    for cmd in commands:
        try:
            cp = run_cmd(cmd, cwd=build_dir, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logs.append((cmd, -999, "", repr(exc)))
            continue
        out = cp.stdout.decode(errors="replace")
        err = cp.stderr.decode(errors="replace")
        logs.append((cmd, cp.returncode, out, err))
        feats = parse_gcov_text(out)
        if cp.returncode == 0 and feats:
            return feats, out, err

    # Fallback: some gcov builds do not support -t. Generate .gcov file.
    cmd = [gcov, "-b", "-c", "-o", str(build_dir), "buggy.c"]
    try:
        cp = run_cmd(cmd, cwd=build_dir, timeout=60)
        out = cp.stdout.decode(errors="replace")
        err = cp.stderr.decode(errors="replace")
        logs.append((cmd, cp.returncode, out, err))
        gcov_files = list(build_dir.glob("*.gcov"))
        for gf in gcov_files:
            txt = gf.read_text(encoding="utf-8", errors="replace")
            feats = parse_gcov_text(txt)
            if feats:
                return feats, txt, err
    except (OSError, subprocess.TimeoutExpired) as exc:
        logs.append((cmd, -999, "", repr(exc)))

    detail = "\n\n".join(
        f"CMD: {' '.join(map(str, c))}\nRC={rc}\nSTDOUT:\n{o[-2000:]}\nSTDERR:\n{e[-2000:]}"
        for c, rc, o, e in logs
    )
    raise RuntimeError("gcov did not produce parseable trace features.\n" + detail)


# ---------------------------------------------------------------------------
# Similarity analysis
# ---------------------------------------------------------------------------

def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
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
    if denom == 0:
        return 1.0
    return float(max(0.0, 1.0 - float(np.sum(np.abs(a - b))) / denom))


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    if len(a) == 0:
        return float("nan")
    k = min(k, len(a))
    ia = set(np.argsort(np.abs(a))[-k:].tolist())
    ib = set(np.argsort(np.abs(b))[-k:].tolist())
    return float(len(ia & ib) / k)


def metrics(a: np.ndarray, b: np.ndarray, top_k: int) -> Dict[str, float]:
    return {
        "cosine_similarity": safe_cosine(a, b),
        "sign_agreement": sign_agreement(a, b),
        "changed_feature_jaccard": changed_feature_jaccard(a, b),
        f"top_{top_k}_overlap": topk_overlap(a, b, top_k),
        "normalized_l1_similarity": normalized_l1_similarity(a, b),
    }


def row_vector(row: pd.Series, feature_cols: List[str]) -> np.ndarray:
    return row[feature_cols].astype(float).to_numpy()


def select_named(df: pd.DataFrame, name: Optional[str], default_idx: int, role: str) -> pd.Series:
    if name is None:
        return df.iloc[default_idx]
    m = df[df["test_name"].astype(str) == str(name)]
    if m.empty:
        raise SystemExit(f"{role} test not found: {name}")
    return m.iloc[0]


def summarize_metric_frame(df: pd.DataFrame, metric_cols: List[str]) -> dict:
    result = {}
    for c in metric_cols:
        vals = pd.to_numeric(df[c], errors="coerce").dropna()
        result[c] = {
            "n": int(len(vals)),
            "mean": float(vals.mean()) if len(vals) else None,
            "median": float(vals.median()) if len(vals) else None,
            "min": float(vals.min()) if len(vals) else None,
            "max": float(vals.max()) if len(vals) else None,
        }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject-dir", required=True, help="One CodeFlaws subject folder")
    ap.add_argument("--gcc", default="C:/msys64/ucrt64/bin/gcc.exe")
    ap.add_argument("--gcov", default="C:/msys64/ucrt64/bin/gcov.exe")
    ap.add_argument("--out-dir", default="rq1_stage2_output")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--p1", default=None)
    ap.add_argument("--p2", default=None)
    ap.add_argument("--f1", default=None)
    ap.add_argument("--f2", default=None)
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    subject_dir = Path(args.subject_dir).resolve()
    if not subject_dir.is_dir():
        raise SystemExit(f"Subject directory not found: {subject_dir}")

    out_dir = Path(args.out_dir).resolve() / subject_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = out_dir / "_coverage_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    buggy_source = find_buggy_source(subject_dir)
    tests = discover_tests(subject_dir)
    if not tests:
        raise SystemExit("No CodeFlaws input/output pairs were found.")

    print("=" * 78)
    print("RQ1 STAGE 2 - EXECUTION TRACE CONSISTENCY")
    print("=" * 78)
    print(f"Subject      : {subject_dir.name}")
    print(f"Buggy source : {buggy_source.name}")
    print(f"Tests found  : {len(tests)}")
    print("Compiling BUGGY program only with gcov instrumentation...")

    try:
        exe, dialect, compile_attempts = compile_buggy_with_coverage(
            buggy_source, build_dir, args.gcc
        )
    except Exception as exc:
        (out_dir / "compile_failure.txt").write_text(str(exc), encoding="utf-8")
        raise

    (out_dir / "00_compile_attempts.json").write_text(
        json.dumps(compile_attempts, indent=2), encoding="utf-8"
    )
    print(f"Compiled with : {dialect}")

    rows = []
    raw_trace_dir = out_dir / "raw_gcov"
    raw_trace_dir.mkdir(exist_ok=True)

    for idx, (suite, inp, expected) in enumerate(tests, 1):
        clear_coverage_runtime_data(build_dir)
        input_bytes = inp.read_bytes()
        expected_bytes = expected.read_bytes()

        status = "ERROR"
        rc = None
        actual = b""
        stderr = b""
        trace: Dict[str, float] = {}

        try:
            cp = subprocess.run(
                [str(exe)],
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(subject_dir),
                timeout=args.timeout,
                check=False,
            )
            rc = cp.returncode
            actual = cp.stdout
            stderr = cp.stderr
            if rc == 0:
                status = "PASS" if outputs_equal(actual, expected_bytes) else "FAIL"
            else:
                status = "FAIL"  # abnormal termination exposes buggy behavior

            # gcda is normally flushed on normal exit. If a crashed test did not
            # produce it, trace collection may fail and that execution is marked.
            trace, gcov_out, gcov_err = collect_gcov_features(build_dir, args.gcov)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", inp.name)
            (raw_trace_dir / f"{safe_name}.gcov.txt").write_text(
                gcov_out, encoding="utf-8", errors="replace"
            )
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
        except OSError as exc:
            status = "ERROR"
            stderr = repr(exc).encode()
        except Exception as exc:
            # Preserve PASS/FAIL result if execution succeeded but trace extraction
            # failed; exclude this test from trace analysis by leaving trace empty.
            stderr = (stderr.decode(errors="replace") + "\nTRACE ERROR: " + repr(exc)).encode()

        record = {
            "subject": subject_dir.name,
            "suite": suite,
            "test_name": inp.name,
            "expected_file": expected.name,
            "status": status,
            "returncode": rc,
            "trace_ok": bool(trace),
            "stderr": stderr.decode(errors="replace")[-1000:],
        }
        record.update(trace)
        rows.append(record)
        print(f"[{idx:3d}/{len(tests)}] {inp.name}: {status}; trace_features={len(trace)}")

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(out_dir / "01_test_execution_and_raw_traces.csv", index=False)

    # Analyze only successful trace collections with PASS/FAIL labels.
    df = raw_df[(raw_df["trace_ok"] == True) & (raw_df["status"].isin(["PASS", "FAIL"]))].copy()
    meta_cols = {
        "subject", "suite", "test_name", "expected_file", "status",
        "returncode", "trace_ok", "stderr"
    }
    feature_cols = sorted(
        [c for c in df.columns if c not in meta_cols],
        key=lambda x: (0 if x.startswith("line_") else 1, x),
    )
    if not feature_cols:
        raise SystemExit(f"No usable trace features were collected. See {out_dir}")

    # Missing feature means that gcov did not report the element in that run -> 0.
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.to_csv(out_dir / "02_aligned_trace_feature_matrix.csv", index=False)

    passes = df[df["status"] == "PASS"].sort_values("test_name").reset_index(drop=True)
    fails = df[df["status"] == "FAIL"].sort_values("test_name").reset_index(drop=True)

    print()
    print(f"Usable PASS traces: {len(passes)}")
    print(f"Usable FAIL traces: {len(fails)}")
    print(f"Aligned trace features: {len(feature_cols)}")

    if len(passes) < 2 or len(fails) < 2:
        raise SystemExit(
            "Need at least 2 PASS and 2 FAIL executions with valid traces for "
            "pairwise RQ1 analysis."
        )

    p1 = select_named(passes, args.p1, 0, "P1")
    p2 = select_named(passes, args.p2, 1, "P2")
    f1 = select_named(fails, args.f1, 0, "F1")
    f2 = select_named(fails, args.f2, 1, "F2")

    if p1["test_name"] == p2["test_name"] or f1["test_name"] == f2["test_name"]:
        raise SystemExit("P1/P2 and F1/F2 must be distinct tests.")

    vp1, vp2 = row_vector(p1, feature_cols), row_vector(p2, feature_cols)
    vf1, vf2 = row_vector(f1, feature_cols), row_vector(f2, feature_cols)
    d1, d2 = vf1 - vp1, vf2 - vp2

    selected_metrics = metrics(d1, d2, args.top_k)
    selected_row = {
        "subject": subject_dir.name,
        "P1": p1["test_name"], "F1": f1["test_name"],
        "P2": p2["test_name"], "F2": f2["test_name"],
        "D1_changed_features": int(np.count_nonzero(d1)),
        "D2_changed_features": int(np.count_nonzero(d2)),
        **selected_metrics,
    }
    pd.DataFrame([selected_row]).to_csv(
        out_dir / "03_selected_pair_deviation_similarity.csv", index=False
    )

    dev_df = pd.DataFrame({
        "feature": feature_cols,
        "P1": vp1, "F1": vf1, "D1_F1_minus_P1": d1,
        "P2": vp2, "F2": vf2, "D2_F2_minus_P2": d2,
    })
    dev_df["abs_D1"] = np.abs(d1)
    dev_df["abs_D2"] = np.abs(d2)
    dev_df["same_direction"] = np.sign(d1) == np.sign(d2)
    dev_df.sort_values(
        ["abs_D1", "abs_D2"], ascending=False
    ).to_csv(out_dir / "04_selected_pair_deviation_vectors.csv", index=False)

    # All independent pair-vs-pair comparisons, to avoid relying on one lucky pair.
    pf_devs = []
    for _, pr in passes.iterrows():
        pv = row_vector(pr, feature_cols)
        for _, fr in fails.iterrows():
            fv = row_vector(fr, feature_cols)
            pf_devs.append({
                "pass_test": pr["test_name"],
                "fail_test": fr["test_name"],
                "dev": fv - pv,
            })

    all_pair_rows = []
    for i, a in enumerate(pf_devs):
        for b in pf_devs[i + 1:]:
            if a["pass_test"] == b["pass_test"] or a["fail_test"] == b["fail_test"]:
                continue
            all_pair_rows.append({
                "subject": subject_dir.name,
                "P_a": a["pass_test"], "F_a": a["fail_test"],
                "P_b": b["pass_test"], "F_b": b["fail_test"],
                **metrics(a["dev"], b["dev"], args.top_k),
            })
    all_pairs_df = pd.DataFrame(all_pair_rows)
    all_pairs_df.to_csv(out_dir / "05_all_independent_pair_comparisons.csv", index=False)

    # Passing baseline analysis requested as the second step.
    pass_matrix = passes[feature_cols].astype(float).to_numpy()
    baseline = np.median(pass_matrix, axis=0)
    pd.DataFrame({
        "feature": feature_cols,
        "passing_median_baseline": baseline,
    }).to_csv(out_dir / "06_passing_median_baseline.csv", index=False)

    fail_dev_rows = []
    fail_dev_vectors = []
    for _, fr in fails.iterrows():
        fv = row_vector(fr, feature_cols)
        d = fv - baseline
        fail_dev_vectors.append((fr["test_name"], d))
        rec = {"test_name": fr["test_name"]}
        rec.update({f: float(v) for f, v in zip(feature_cols, d)})
        fail_dev_rows.append(rec)
    pd.DataFrame(fail_dev_rows).to_csv(
        out_dir / "07_fail_deviations_from_passing_baseline.csv", index=False
    )

    baseline_pair_rows = []
    for (ta, da), (tb, db) in itertools.combinations(fail_dev_vectors, 2):
        baseline_pair_rows.append({
            "subject": subject_dir.name,
            "fail_a": ta,
            "fail_b": tb,
            **metrics(da, db, args.top_k),
        })
    baseline_pairs_df = pd.DataFrame(baseline_pair_rows)
    baseline_pairs_df.to_csv(
        out_dir / "08_baseline_fail_deviation_similarity.csv", index=False
    )

    metric_cols = list(selected_metrics.keys())
    summary = {
        "subject": subject_dir.name,
        "buggy_source": buggy_source.name,
        "compile_dialect": dialect,
        "tests_discovered": len(tests),
        "usable_pass_traces": len(passes),
        "usable_fail_traces": len(fails),
        "trace_feature_count": len(feature_cols),
        "selected_pair": selected_row,
        "all_independent_pair_comparisons": {
            "n": int(len(all_pairs_df)),
            "metrics": summarize_metric_frame(all_pairs_df, metric_cols)
            if len(all_pairs_df) else {},
        },
        "passing_baseline": {
            "type": "feature-wise median of PASS execution traces",
            "fail_pair_comparisons": int(len(baseline_pairs_df)),
            "metrics": summarize_metric_frame(baseline_pairs_df, metric_cols)
            if len(baseline_pairs_df) else {},
        },
        "interpretation": (
            "Higher agreement means the direction/pattern of failing behavioral "
            "deviation is more reproducible. Do not classify a subject using an "
            "arbitrary fixed similarity threshold; report the values/distributions "
            "and later compare them with a randomized or passing-control baseline."
        ),
    }
    (out_dir / "09_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8"
    )

    print("\n" + "-" * 78)
    print("A) SELECTED INDEPENDENT PASS-FAIL PAIRS")
    print("-" * 78)
    print(f"D1 = {f1['test_name']} - {p1['test_name']}")
    print(f"D2 = {f2['test_name']} - {p2['test_name']}")
    for k, v in selected_metrics.items():
        if isinstance(v, float) and not math.isnan(v):
            print(f"{k:28s}: {v:.6f}")
        else:
            print(f"{k:28s}: {v}")

    print("\n" + "-" * 78)
    print("B) PASSING-BASELINE FAILING-DEVIATION CONSISTENCY")
    print("-" * 78)
    if len(baseline_pairs_df):
        bs = summarize_metric_frame(baseline_pairs_df, metric_cols)
        for k in metric_cols:
            s = bs[k]
            if s["median"] is not None:
                print(
                    f"{k:28s}: median={s['median']:.6f}, "
                    f"mean={s['mean']:.6f}, n={s['n']}"
                )

    print(f"\nAll outputs saved to: {out_dir}")
    print("\nMain files to inspect first:")
    print("  03_selected_pair_deviation_similarity.csv")
    print("  04_selected_pair_deviation_vectors.csv")
    print("  08_baseline_fail_deviation_similarity.csv")
    print("  09_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
