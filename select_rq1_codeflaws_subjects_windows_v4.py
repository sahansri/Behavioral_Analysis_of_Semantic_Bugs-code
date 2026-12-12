#!/usr/bin/env python3
"""
Windows-friendly CodeFlaws subject selector for RQ1 (v4: WRONG_ANSWER-only + clean runtime + PE-safe).

IMPORTANT DESIGN CHOICES
------------------------
1. This script focuses ONLY on the BUGGY submission as executable program code.
   It never compiles or executes the accepted source file.
2. Subjects are filtered BEFORE behavioral analysis using CodeFlaws metadata.
   By default, only official error type WRONG_ANSWER is eligible.
3. By default, a subject is eligible only when all discovered tests terminate
   normally; TIMEOUT / RUNTIME_ERROR / EXEC_ERROR are not semantic FAILs.

Expected output files (output*, heldout-output*) are used only as the benchmark
oracle to decide whether a buggy-program execution is PASS or FAIL.

Why this version is more robust on Windows:
  1. It can use the subject's own CodeFlaws Makefile first. CodeFlaws documents
     that each subject Makefile contains the recommended compiler flags.
  2. If Makefile compilation is unavailable/fails, it falls back to several
     direct C dialects: gnu11 -> gnu99 -> gnu89.
  3. It records every compile attempt and the successful strategy.
  4. It supports make / mingw32-make and clang / gcc on Windows.
  5. It validates that every selected executable is a real Windows PE file.
  6. On Windows it skips subject Makefiles by default; pass --make auto to enable them.
  7. All compiler input/output paths are absolute, so changing cwd to the CodeFlaws
     subject directory cannot break the linker output path.

Outputs:
  rq1_subject_selection.csv
  rq1_test_results.csv
  rq1_eligible_subjects.txt
  rq1_compile_attempts.csv
  rq1_metadata_filter_audit.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional


SUBJECT_RE = re.compile(
    r"^(?P<prefix>.+)-bug-(?P<buggy_id>\d+)-(?P<accepted_id>\d+)$"
)


@dataclass
class CompileAttempt:
    subject: str
    attempt_no: int
    strategy: str
    command: str
    return_code: Optional[int]
    success: bool
    message: str


@dataclass
class TestResult:
    subject: str
    suite: str
    test_name: str
    input_file: str
    expected_file: str
    status: str
    return_code: Optional[int]
    elapsed_ms: Optional[float]
    stdout_bytes: int
    stderr_bytes: int


@dataclass
class SubjectResult:
    subject: str
    subject_dir: str
    buggy_source: str
    compile_status: str
    compile_strategy: str
    compile_attempt_count: int
    compile_message: str
    total_test_pairs: int
    valid_executions: int
    pass_count: int
    fail_count: int
    timeout_count: int
    runtime_error_count: int
    missing_expected_count: int
    eligible: bool
    exclusion_reason: str
    official_defect_class: str = ""
    official_error_type: str = ""
    metadata_status: str = ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Select CodeFlaws subjects for RQ1 using ONLY buggy program execution."
    )
    p.add_argument("--root", required=True, type=Path,
                   help="CodeFlaws root or benchmark directory.")
    p.add_argument("--out-dir", type=Path, default=Path("rq1_selection_output"))
    p.add_argument("--min-pass", type=int, default=3)
    p.add_argument("--min-fail", type=int, default=3)
    p.add_argument("--target-eligible", type=int, default=20,
                   help="Stop after N eligible subjects; 0 = evaluate all.")
    p.add_argument("--candidate-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cc", default="gcc",
                   help="Compiler command/path. On MSYS2 Windows, gcc is recommended for selection."
                        " Clang is also supported.")
    p.add_argument("--make", dest="make_cmd", default=("none" if os.name == "nt" else "auto"),
                   help="make command/path, 'auto' to find make/mingw32-make, or 'none' to skip Makefile. "
                        "Default on Windows is 'none' to avoid stale/Linux artifacts in subject folders.")
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--compare", choices=("tokens", "lines", "exact"), default="exact")
    p.add_argument("--include-repair", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-heldout", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra-cflag", action="append", default=[])
    p.add_argument("--no-online-judge-define", action="store_true",
                   help="Do not add -DONLINE_JUDGE to direct fallback builds.")
    p.add_argument(
        "--defect-info",
        type=Path,
        default=None,
        help=(
            "Path to CodeFlaws all-script/codeflaws-defect-detail-info.txt. "
            "If omitted, the script auto-searches near --root."
        ),
    )
    p.add_argument(
        "--required-error-type",
        default="WRONG_ANSWER",
        help="Official CodeFlaws error type required for inclusion. Default: WRONG_ANSWER.",
    )
    p.add_argument(
        "--allow-abnormal-tests",
        action="store_true",
        help=(
            "Allow a subject to remain eligible even if some discovered tests TIMEOUT, "
            "RUNTIME_ERROR, or EXEC_ERROR. Default is strict: any abnormal test excludes "
            "the subject from eligibility."
        ),
    )
    p.add_argument(
        "--exclude-subjects-file",
        type=Path,
        default=None,
        help=(
            "Optional text file with one full CodeFlaws subject ID per line. "
            "Use this to exclude previously analyzed development subjects."
        ),
    )
    return p.parse_args()


def candidate_subject_dirs(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"CodeFlaws root does not exist: {root}")
    if (root / "benchmark").is_dir():
        root = root / "benchmark"
    return [p for p in root.iterdir() if p.is_dir() and SUBJECT_RE.match(p.name)]


def find_defect_info_file(root: Path, explicit: Optional[Path]) -> Optional[Path]:
    """Locate CodeFlaws all-script/codeflaws-defect-detail-info.txt."""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        return p if p.is_file() else None

    root = root.expanduser().resolve()
    candidates = [
        root / "all-script" / "codeflaws-defect-detail-info.txt",
        root.parent / "all-script" / "codeflaws-defect-detail-info.txt",
        root / "codeflaws" / "all-script" / "codeflaws-defect-detail-info.txt",
    ]

    if root.name.lower() == "benchmark":
        candidates.append(
            root.parent / "all-script" / "codeflaws-defect-detail-info.txt"
        )

    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def canonical_error_type(value: str) -> str:
    return re.sub(r"\s+", "_", value.strip().upper())


def load_defect_info(path: Path) -> dict[str, dict[str, str]]:
    """
    Parse CodeFlaws metadata lines.

    Official file format is whitespace separated, for example:
      99-A-bug-1846295-1846297 DCCR WRONG_ANSWER ~string

    We use:
      token 1 -> full subject ID
      token 2 -> defect class
      token 3 -> error type
    """
    mapping: dict[str, dict[str, str]] = {}

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue

            parts = s.split()
            if len(parts) < 3:
                continue

            subject = parts[0]
            if not SUBJECT_RE.match(subject):
                continue

            mapping[subject] = {
                "defect_class": parts[1],
                "error_type": canonical_error_type(parts[2]),
                "raw_line": s,
                "line_no": str(line_no),
            }

    return mapping


def load_excluded_subjects(path: Optional[Path]) -> set[str]:
    if path is None:
        return set()

    p = path.expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Exclude-subjects file not found: {p}")

    result: set[str] = set()
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            result.add(s)
    return result


def locate_buggy_source(subject_dir: Path) -> Optional[Path]:
    """Strictly locate the buggy source. Never fall back to accepted source."""
    m = SUBJECT_RE.match(subject_dir.name)
    if not m:
        return None
    prefix = m.group("prefix")
    buggy_id = m.group("buggy_id")
    source = subject_dir / f"{prefix}-{buggy_id}.c"
    return source if source.is_file() else None


def expected_for_input(input_path: Path) -> tuple[Optional[Path], Optional[str]]:
    name = input_path.name
    if name.startswith("heldout-input"):
        suffix = name[len("heldout-input"):]
        return input_path.with_name("heldout-output" + suffix), "heldout"
    if name.startswith("input"):
        suffix = name[len("input"):]
        return input_path.with_name("output" + suffix), "repair"
    return None, None


def discover_tests(subject_dir: Path, include_repair: bool, include_heldout: bool):
    pairs = []
    missing = 0
    for p in sorted(subject_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        expected, suite = expected_for_input(p)
        if expected is None:
            continue
        if suite == "repair" and not include_repair:
            continue
        if suite == "heldout" and not include_heldout:
            continue
        if expected.is_file():
            pairs.append((p, expected, suite))
        else:
            missing += 1
    return pairs, missing


def decode_message(data: bytes, limit: int = 1800) -> str:
    s = data.decode("utf-8", errors="replace").strip().replace("\r\n", "\n")
    if len(s) > limit:
        s = s[:limit] + " ..."
    return s


def resolve_make(make_arg: str) -> Optional[str]:
    if make_arg.lower() == "none":
        return None
    if make_arg.lower() != "auto":
        return shutil.which(make_arg) or (make_arg if Path(make_arg).exists() else None)
    for name in ("make", "mingw32-make"):
        found = shutil.which(name)
        if found:
            return found
    return None


def compiler_is_mingw_or_gcc(cc: str) -> bool:
    try:
        cp = subprocess.run([cc, "--version"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=10, check=False)
        s = cp.stdout.decode("utf-8", errors="replace").lower()
        return "gcc" in s or "mingw" in s or "msys" in s
    except Exception:
        return False


def is_windows_pe_executable(path: Path) -> bool:
    """Return True only for a Windows PE executable on Windows.

    This prevents accidentally copying/running a stale Linux ELF binary from a
    CodeFlaws subject directory and renaming it to .exe, which causes WinError 216.
    On non-Windows hosts, any non-empty regular file is accepted.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if os.name != "nt":
        return True
    try:
        with path.open("rb") as f:
            if f.read(2) != b"MZ":
                return False
            f.seek(0x3C)
            raw = f.read(4)
            if len(raw) != 4:
                return False
            pe_offset = int.from_bytes(raw, "little", signed=False)
            if pe_offset <= 0 or pe_offset > path.stat().st_size - 4:
                return False
            f.seek(pe_offset)
            return f.read(4) == b"PE\x00\x00"
    except OSError:
        return False


def try_subject_make(subject: str, source: Path, build_dir: Path,
                     make_cmd: Optional[str], cc: str, attempt_no: int):
    """Compile exactly the buggy FILENAME using the subject Makefile."""
    makefile = source.parent / "Makefile"
    if not make_cmd or not makefile.is_file():
        return None, None

    stem = source.stem
    # IMPORTANT on Windows: prefer .exe and never accept a Linux/ELF artifact
    # merely because an extensionless file with the same stem already exists.
    possible = [source.parent / f"{stem}.exe", source.parent / stem]
    existed_before = {p: p.exists() for p in possible}

    cmd = [make_cmd, f"FILENAME={stem}"]
    # Let the Makefile choose its flags. Only set compiler if the user explicitly supplied one.
    if cc:
        cmd.append(f"CC={cc}")

    try:
        cp = subprocess.run(cmd, cwd=source.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=60, check=False)
        message = decode_message(cp.stderr or cp.stdout)
    except subprocess.TimeoutExpired:
        att = CompileAttempt(subject, attempt_no, "subject_makefile", " ".join(cmd),
                             None, False, "compile_timeout")
        return None, att
    except OSError as e:
        att = CompileAttempt(subject, attempt_no, "subject_makefile", " ".join(cmd),
                             None, False, f"make_error: {e}")
        return None, att

    existing_outputs = [p for p in possible if p.is_file()]
    built = next((p for p in existing_outputs if is_windows_pe_executable(p)), None)
    success = cp.returncode == 0 and built is not None

    if cp.returncode == 0 and built is None and existing_outputs:
        kinds = ", ".join(p.name for p in existing_outputs)
        message = (message + " | " if message else "") + \
                  f"make produced/found incompatible non-Windows artifact(s): {kinds}; falling back to direct compile"

    att = CompileAttempt(subject, attempt_no, "subject_makefile", " ".join(cmd),
                         cp.returncode, success, message or ("ok" if success else "make_failed"))

    if not success:
        return None, att

    dest = build_dir / "program.exe"
    shutil.copy2(built, dest)
    if not is_windows_pe_executable(dest):
        att.success = False
        att.message = (att.message + " | copied artifact is not a valid Windows PE executable").strip(" |")
        try:
            dest.unlink()
        except OSError:
            pass
        return None, att

    # Avoid leaving a new binary inside the benchmark directory.
    for p in possible:
        if p.exists() and not existed_before[p]:
            try:
                p.unlink()
            except OSError:
                pass

    return dest, att


def try_direct_compile(subject: str, source: Path, build_dir: Path, cc: str,
                       dialect: str, extra_cflags: list[str], online_judge: bool,
                       add_lm: bool, attempt_no: int):
    # IMPORTANT: subprocess below runs with cwd=source.parent. Therefore every
    # compiler path must be absolute; otherwise a relative --out-dir is resolved
    # inside the CodeFlaws subject directory and the linker cannot create the EXE.
    source = source.resolve()
    build_dir = build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = (build_dir / f"program_{dialect}.exe").resolve()
    cmd = [cc, str(source), f"-std={dialect}", "-O0"]
    if online_judge:
        cmd.append("-DONLINE_JUDGE")
    cmd.extend(extra_cflags)
    cmd.extend(["-o", str(exe)])
    if add_lm:
        cmd.append("-lm")

    try:
        cp = subprocess.run(cmd, cwd=source.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=60, check=False)
        msg = decode_message(cp.stderr)
    except FileNotFoundError:
        att = CompileAttempt(subject, attempt_no, f"direct_{dialect}", " ".join(cmd),
                             None, False, f"compiler_not_found: {cc}")
        return None, att
    except subprocess.TimeoutExpired:
        att = CompileAttempt(subject, attempt_no, f"direct_{dialect}", " ".join(cmd),
                             None, False, "compile_timeout")
        return None, att

    success = cp.returncode == 0 and exe.exists() and is_windows_pe_executable(exe)
    if cp.returncode == 0 and exe.exists() and not is_windows_pe_executable(exe):
        msg = (msg + " | " if msg else "") + "compiler output is not a valid Windows PE executable"
    att = CompileAttempt(subject, attempt_no, f"direct_{dialect}", " ".join(cmd),
                         cp.returncode, success, msg or ("ok" if success else "compile_failed"))
    return (exe if success else None), att


def compile_buggy_windows(subject: str, source: Path, build_dir: Path, cc: str,
                          make_cmd: Optional[str], extra_cflags: list[str],
                          online_judge: bool):
    attempts: list[CompileAttempt] = []
    n = 1

    # First: official subject Makefile, because CodeFlaws says it carries
    # the recommended Codeforces CFLAGS for that subject.
    exe, att = try_subject_make(subject, source, build_dir, make_cmd, cc, n)
    if att is not None:
        attempts.append(att)
        n += 1
        if exe is not None:
            return exe, "subject_makefile", attempts

    add_lm = compiler_is_mingw_or_gcc(cc)

    # Fallback dialects handle old contest C syntax better than forcing one standard.
    for dialect in ("gnu11", "gnu99", "gnu89"):
        exe, att = try_direct_compile(
            subject, source, build_dir, cc, dialect, extra_cflags,
            online_judge, add_lm, n
        )
        attempts.append(att)
        n += 1
        if exe is not None:
            return exe, f"direct_{dialect}", attempts

    return None, "", attempts


def normalize_lines(data: bytes) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [x.rstrip() for x in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def outputs_equal(actual: bytes, expected: bytes, mode: str) -> bool:
    if mode == "exact":
        return actual == expected
    if mode == "lines":
        return normalize_lines(actual) == normalize_lines(expected)
    return actual.decode("utf-8", errors="replace").split() == \
           expected.decode("utf-8", errors="replace").split()


def run_test(exe: Path, subject_name: str, input_file: Path, expected_file: Path,
             suite: str, timeout_s: float, compare_mode: str) -> TestResult:
    input_bytes = input_file.read_bytes()
    expected_bytes = expected_file.read_bytes()
    t0 = time.perf_counter()
    try:
        cp = subprocess.run([str(exe)], input=input_bytes, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=exe.parent,
                            timeout=timeout_s, check=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return TestResult(subject_name, suite, input_file.name, str(input_file),
                          str(expected_file), "TIMEOUT", None, round(elapsed, 3),
                          len(exc.stdout or b""), len(exc.stderr or b""))
    except OSError as exc:
        # Do not abort the whole subject scan for one host-incompatible executable.
        elapsed = (time.perf_counter() - t0) * 1000.0
        msg = str(exc).encode("utf-8", errors="replace")
        return TestResult(subject_name, suite, input_file.name, str(input_file),
                          str(expected_file), "EXEC_ERROR", None, round(elapsed, 3),
                          0, len(msg))

    status = "RUNTIME_ERROR" if cp.returncode != 0 else \
             ("PASS" if outputs_equal(cp.stdout, expected_bytes, compare_mode) else "FAIL")
    return TestResult(subject_name, suite, input_file.name, str(input_file),
                      str(expected_file), status, cp.returncode, round(elapsed, 3),
                      len(cp.stdout), len(cp.stderr))


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    args = parse_args()

    # Convert filesystem roots to absolute paths before any subprocess changes cwd.
    args.root = args.root.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cc_resolved = shutil.which(args.cc) or (args.cc if Path(args.cc).exists() else None)
    if not cc_resolved:
        print(f"ERROR: compiler not found: {args.cc}", file=sys.stderr)
        print("On MSYS2 Windows try: --cc C:/msys64/mingw64/bin/gcc.exe", file=sys.stderr)
        return 2
    # Keep compiler invocation deterministic on Windows.
    args.cc = str(Path(cc_resolved).resolve()) if Path(cc_resolved).exists() else cc_resolved

    make_cmd = resolve_make(args.make_cmd)
    if args.make_cmd.lower() != "none" and not make_cmd:
        print("NOTE: make/mingw32-make not found; using direct compiler fallbacks only.")

    all_subjects = candidate_subject_dirs(args.root)
    if not all_subjects:
        print("ERROR: no CodeFlaws subjects found.", file=sys.stderr)
        return 2

    defect_info_path = find_defect_info_file(args.root, args.defect_info)
    if defect_info_path is None:
        print(
            "ERROR: CodeFlaws defect metadata not found. "
            "Pass --defect-info PATH_TO/codeflaws-defect-detail-info.txt",
            file=sys.stderr,
        )
        return 2

    defect_info = load_defect_info(defect_info_path)
    if not defect_info:
        print(
            f"ERROR: no usable subject metadata parsed from: {defect_info_path}",
            file=sys.stderr,
        )
        return 2

    try:
        excluded_subjects = load_excluded_subjects(args.exclude_subjects_file)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    required_error_type = canonical_error_type(args.required_error_type)

    metadata_audit: list[dict] = []
    filtered_subjects: list[Path] = []
    preexcluded_results: list[SubjectResult] = []

    for subject_dir in sorted(all_subjects, key=lambda p: p.name):
        subject = subject_dir.name
        meta = defect_info.get(subject)

        if meta is None:
            metadata_audit.append({
                "subject": subject,
                "official_defect_class": "",
                "official_error_type": "",
                "keep_for_execution": False,
                "reason": "missing_from_codeflaws_defect_info",
            })
            preexcluded_results.append(SubjectResult(
                subject, str(subject_dir), "", "NOT_RUN", "", 0,
                "metadata_missing", 0, 0, 0, 0, 0, 0, 0, False,
                "missing_from_codeflaws_defect_info",
                "", "", "MISSING",
            ))
            continue

        error_type = canonical_error_type(meta["error_type"])
        defect_class = meta["defect_class"]

        if error_type != required_error_type:
            metadata_audit.append({
                "subject": subject,
                "official_defect_class": defect_class,
                "official_error_type": error_type,
                "keep_for_execution": False,
                "reason": f"official_error_type_not_{required_error_type}",
            })
            preexcluded_results.append(SubjectResult(
                subject, str(subject_dir), "", "NOT_RUN", "", 0,
                "filtered_by_official_error_type", 0, 0, 0, 0, 0, 0, 0, False,
                f"official_error_type_not_{required_error_type}",
                defect_class, error_type, "FILTERED",
            ))
            continue

        if subject in excluded_subjects:
            metadata_audit.append({
                "subject": subject,
                "official_defect_class": defect_class,
                "official_error_type": error_type,
                "keep_for_execution": False,
                "reason": "excluded_by_subject_list",
            })
            preexcluded_results.append(SubjectResult(
                subject, str(subject_dir), "", "NOT_RUN", "", 0,
                "excluded_by_subject_list", 0, 0, 0, 0, 0, 0, 0, False,
                "excluded_by_subject_list",
                defect_class, error_type, "FILTERED",
            ))
            continue

        metadata_audit.append({
            "subject": subject,
            "official_defect_class": defect_class,
            "official_error_type": error_type,
            "keep_for_execution": True,
            "reason": "",
        })
        filtered_subjects.append(subject_dir)

    subjects = filtered_subjects

    rng = random.Random(args.seed)
    rng.shuffle(subjects)
    if args.candidate_limit > 0:
        subjects = subjects[:args.candidate_limit]

    print(f"All benchmark subjects: {len(all_subjects)}")
    print(
        f"Official {required_error_type} candidates after metadata/exclusion filter: "
        f"{len(filtered_subjects)}"
    )
    print(f"Candidates scheduled for execution: {len(subjects)}")
    print(f"Metadata source: {defect_info_path}")
    print("Program focus: BUGGY SOURCE ONLY (accepted source is never compiled/executed)")
    print(f"Compiler: {args.cc}")
    print(f"Make: {make_cmd or 'disabled/unavailable'}")
    print(f"Eligibility: PASS >= {args.min_pass}, FAIL >= {args.min_fail}")
    print(
        "Runtime eligibility: "
        + ("abnormal tests allowed" if args.allow_abnormal_tests
           else "STRICT normal termination for every discovered test")
    )

    subject_results: list[SubjectResult] = list(preexcluded_results)
    test_results: list[TestResult] = []
    compile_attempts: list[CompileAttempt] = []
    eligible_count = 0

    build_root = args.out_dir / ".rq1_build"
    build_root.mkdir(parents=True, exist_ok=True)

    for idx, subject_dir in enumerate(subjects, 1):
        subject = subject_dir.name
        meta = defect_info[subject]
        defect_class = meta["defect_class"]
        error_type = canonical_error_type(meta["error_type"])

        # Safety assertion: no non-WRONG_ANSWER (or other requested type)
        # can reach compilation/execution.
        if error_type != required_error_type:
            raise RuntimeError(
                f"Internal filter error: {subject} has error type {error_type}"
            )

        source = locate_buggy_source(subject_dir)
        if source is None:
            subject_results.append(SubjectResult(
                subject, str(subject_dir), "", "NOT_RUN", "", 0,
                "buggy_source_not_found", 0, 0, 0, 0, 0, 0, 0, False,
                "buggy_source_not_found"
            ))
            subject_results[-1].official_defect_class = defect_class
            subject_results[-1].official_error_type = error_type
            subject_results[-1].metadata_status = "VERIFIED"
            print(f"[{idx}] {subject}: excluded (buggy source not found)")
            continue

        pairs, missing_expected = discover_tests(
            subject_dir, args.include_repair, args.include_heldout
        )
        if len(pairs) < args.min_pass + args.min_fail:
            subject_results.append(SubjectResult(
                subject, str(subject_dir), str(source), "NOT_RUN", "", 0,
                "insufficient_test_pairs", len(pairs), 0, 0, 0, 0, 0,
                missing_expected, False, "insufficient_test_pairs"
            ))
            subject_results[-1].official_defect_class = defect_class
            subject_results[-1].official_error_type = error_type
            subject_results[-1].metadata_status = "VERIFIED"
            print(f"[{idx}] {subject}: excluded (only {len(pairs)} test pairs)")
            continue

        subject_build = build_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", subject)
        shutil.rmtree(subject_build, ignore_errors=True)
        subject_build.mkdir(parents=True, exist_ok=True)

        exe, strategy, attempts = compile_buggy_windows(
            subject, source, subject_build, args.cc, make_cmd,
            args.extra_cflag, not args.no_online_judge_define
        )
        compile_attempts.extend(attempts)

        if exe is None:
            last_msg = attempts[-1].message if attempts else "compile_failed"
            subject_results.append(SubjectResult(
                subject, str(subject_dir), str(source), "FAIL", "", len(attempts),
                last_msg, len(pairs), 0, 0, 0, 0, 0, missing_expected,
                False, "compile_failed"
            ))
            short_msg = last_msg.replace("\n", " | ")
            if len(short_msg) > 240:
                short_msg = short_msg[:240] + " ..."
            subject_results[-1].official_defect_class = defect_class
            subject_results[-1].official_error_type = error_type
            subject_results[-1].metadata_status = "VERIFIED"
            print(f"[{idx}] {subject}: excluded (all compile strategies failed)")
            print(f"      last compiler message: {short_msg}")
            continue

        current = []
        for inp, exp, suite in pairs:
            tr = run_test(exe, subject, inp, exp, suite, args.timeout, args.compare)
            current.append(tr)
            test_results.append(tr)

        pass_count = sum(t.status == "PASS" for t in current)
        fail_count = sum(t.status == "FAIL" for t in current)
        timeout_count = sum(t.status == "TIMEOUT" for t in current)
        runtime_count = sum(t.status in {"RUNTIME_ERROR", "EXEC_ERROR"} for t in current)
        valid = pass_count + fail_count

        class_counts_ok = (
            pass_count >= args.min_pass
            and fail_count >= args.min_fail
        )
        runtime_clean = (
            timeout_count == 0
            and runtime_count == 0
        )

        eligible = class_counts_ok and (
            runtime_clean or args.allow_abnormal_tests
        )

        reasons = []
        if pass_count < args.min_pass:
            reasons.append("insufficient_pass")
        if fail_count < args.min_fail:
            reasons.append("insufficient_fail")
        if not args.allow_abnormal_tests:
            if timeout_count > 0:
                reasons.append("contains_timeout_execution")
            if runtime_count > 0:
                reasons.append("contains_runtime_or_exec_error")

        reason = ";".join(reasons)

        if eligible:
            eligible_count += 1

        subject_results.append(SubjectResult(
            subject, str(subject_dir), str(source), "OK", strategy, len(attempts),
            "ok", len(pairs), valid, pass_count, fail_count, timeout_count,
            runtime_count, missing_expected, eligible, reason,
            defect_class, error_type, "VERIFIED"
        ))

        label = "ELIGIBLE" if eligible else f"excluded ({reason})"
        print(f"[{idx}] {subject}: {label}; build={strategy}; "
              f"PASS={pass_count}, FAIL={fail_count}, TIMEOUT={timeout_count}, RE={runtime_count}")

        if args.target_eligible > 0 and eligible_count >= args.target_eligible:
            print(f"Reached target: {eligible_count}")
            break

    write_csv(
        args.out_dir / "rq1_metadata_filter_audit.csv",
        metadata_audit,
        [
            "subject",
            "official_defect_class",
            "official_error_type",
            "keep_for_execution",
            "reason",
        ],
    )

    write_csv(args.out_dir / "rq1_subject_selection.csv",
              (asdict(x) for x in subject_results),
              list(SubjectResult.__dataclass_fields__.keys()))
    write_csv(args.out_dir / "rq1_test_results.csv",
              (asdict(x) for x in test_results),
              list(TestResult.__dataclass_fields__.keys()))
    write_csv(args.out_dir / "rq1_compile_attempts.csv",
              (asdict(x) for x in compile_attempts),
              list(CompileAttempt.__dataclass_fields__.keys()))

    with (args.out_dir / "rq1_eligible_subjects.txt").open("w", encoding="utf-8") as f:
        for x in subject_results:
            if x.eligible:
                f.write(x.subject + "\n")

    compile_failed = sum(x.compile_status == "FAIL" for x in subject_results)
    print("\nDone")
    print(f"All metadata-audited benchmark subjects: {len(all_subjects)}")
    print(f"Executed official {required_error_type} candidates: {len(subjects)}")
    print(f"Eligible: {eligible_count}")
    print(f"Compile failed after all fallbacks: {compile_failed}")
    print(f"Outputs: {args.out_dir.resolve()}")
    print("Inspect rq1_metadata_filter_audit.csv and rq1_subject_selection.csv before Stage 2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
