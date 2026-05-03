"""
scripts/validate_submission.py
-------------------------------
Pre-submission checklist validator for the BIS hackathon.

Checks every item from Section 13.4 of the implementation guide and
reports pass/fail so you can fix issues BEFORE submitting.

Usage:
    python scripts/validate_submission.py
    python scripts/validate_submission.py --results data/results.json

Exit codes:
    0 – all critical checks passed
    1 – one or more critical checks failed
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── ANSI colours ───────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

PASS = f"{GREEN}[PASS]{RESET}"
FAIL = f"{RED}[FAIL]{RESET}"
WARN = f"{YELLOW}[WARN]{RESET}"
INFO = f"[INFO]"


def _pass(msg: str) -> tuple[bool, str]:
    return True,  f"  {PASS} {msg}"

def _fail(msg: str) -> tuple[bool, str]:
    return False, f"  {FAIL} {msg}"

def _warn(msg: str) -> tuple[bool, str]:
    return True,  f"  {WARN} {msg}"

def _info(msg: str) -> tuple[bool, str]:
    return True,  f"  {INFO} {msg}"


# ── Individual checks ──────────────────────────────────────────────────────────

def check_inference_exists() -> tuple[bool, str]:
    if os.path.exists("inference.py"):
        return _pass("inference.py exists at project root")
    return _fail("inference.py NOT found at project root — judges will score zero")

def check_inference_args() -> tuple[bool, str]:
    with open("inference.py", encoding="utf-8") as fh:
        src = fh.read()
    has_input  = "--input"  in src
    has_output = "--output" in src
    if has_input and has_output:
        return _pass("inference.py accepts --input and --output arguments")
    missing = []
    if not has_input:  missing.append("--input")
    if not has_output: missing.append("--output")
    return _fail(f"inference.py missing argument(s): {', '.join(missing)}")

def check_eval_script_exists() -> tuple[bool, str]:
    if os.path.exists("eval_script.py"):
        return _pass("eval_script.py exists at project root")
    return _fail("eval_script.py NOT found — required for automated scoring")

def check_requirements_exists() -> tuple[bool, str]:
    if os.path.exists("requirements.txt"):
        with open("requirements.txt") as fh:
            content = fh.read()
        pkg_count = sum(
            1 for line in content.splitlines()
            if line.strip() and not line.startswith("#")
        )
        return _pass(f"requirements.txt exists ({pkg_count} package entries)")
    return _fail("requirements.txt NOT found")

def check_readme_exists() -> tuple[bool, str]:
    if os.path.exists("README.md"):
        with open("README.md") as fh:
            content = fh.read()
        has_setup     = "install" in content.lower() or "pip" in content.lower()
        has_inference = "inference.py" in content
        if has_setup and has_inference:
            return _pass("README.md exists with setup and inference instructions")
        return _warn("README.md exists but may be missing setup or inference instructions")
    return _warn("README.md NOT found (recommended but not strictly required)")

def check_index_exists() -> tuple[bool, str]:
    artefacts = [
        "data/index/bis_standards.index",
        "data/index/metadata.pkl",
        "data/index/chunks.json",
    ]
    missing = [a for a in artefacts if not os.path.exists(a)]
    if not missing:
        import os as _os
        size_mb = sum(
            _os.path.getsize(a) / (1024 * 1024) for a in artefacts
        )
        return _pass(f"FAISS index artefacts present ({size_mb:.1f} MB total)")
    if len(missing) == len(artefacts):
        return _fail(
            "No FAISS index artefacts found. "
            "Run: python scripts/build_index.py --pdf data/bis_sp21.pdf"
        )
    return _warn(f"Some index artefacts missing: {missing}")

def check_sample_input_exists() -> tuple[bool, str]:
    path = "data/sample_input.json"
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
        return _pass(f"data/sample_input.json exists ({len(data)} queries)")
    return _warn("data/sample_input.json not found (not required but useful for testing)")

def check_no_hardcoded_paths() -> tuple[bool, str]:
    """Check src/ and root Python files for absolute/hardcoded paths."""
    files_to_check: list[str] = ["inference.py"]
    for root, _, files in os.walk("src"):
        for f in files:
            if f.endswith(".py"):
                files_to_check.append(os.path.join(root, f))

    suspicious: list[str] = []
    abs_path_pattern = re.compile(r'["\'](?:/home/|/Users/|C:\\\\|D:\\\\)[^"\']+["\']')
    for filepath in files_to_check:
        try:
            with open(filepath, encoding="utf-8") as fh:
                src = fh.read()
            if abs_path_pattern.search(src):
                suspicious.append(filepath)
        except Exception:
            pass

    if not suspicious:
        return _pass("No hardcoded absolute paths found in Python source files")
    return _fail(
        f"Hardcoded absolute paths found in: {', '.join(suspicious)}. "
        "Replace with relative paths."
    )

def check_output_json_keys(results_path: str) -> tuple[bool, str]:
    """Validate the output JSON has all required fields."""
    if not os.path.exists(results_path):
        return _warn(f"Results file not found: {results_path} (run inference first)")

    with open(results_path, encoding="utf-8") as fh:
        try:
            results = json.load(fh)
        except json.JSONDecodeError as e:
            return _fail(f"results JSON is invalid: {e}")

    if not isinstance(results, list):
        return _fail("results JSON must be a list")

    required_keys = {"id", "retrieved_standards", "latency_seconds", "expected_standards"}
    issues: list[str] = []
    for i, item in enumerate(results[:3]):  # check first 3 items
        missing = required_keys - set(item.keys())
        if missing:
            issues.append(f"item[{i}] missing: {missing}")
        if "retrieved_standards" in item and not isinstance(item["retrieved_standards"], list):
            issues.append(f"item[{i}] retrieved_standards must be a list")
        if "latency_seconds" in item and not isinstance(item["latency_seconds"], (int, float)):
            issues.append(f"item[{i}] latency_seconds must be a number")

    if issues:
        return _fail("Output JSON schema errors: " + "; ".join(issues))

    return _pass(f"Output JSON schema valid ({len(results)} results, all required keys present)")

def check_no_llm_import_without_guard() -> tuple[bool, str]:
    """Warn if openai is imported at module level without a try/except guard."""
    risky_files: list[str] = []
    for root, _, files in os.walk("src"):
        for f in files:
            if not f.endswith(".py"):
                continue
            fpath = os.path.join(root, f)
            with open(fpath, encoding="utf-8") as fh:
                lines = fh.readlines()
            for i, line in enumerate(lines):
                if re.match(r"^(?:import openai|from openai)", line.strip()):
                    # Check if it's inside a try block (look at context)
                    context = "".join(lines[max(0, i-3):i])
                    if "try:" not in context:
                        risky_files.append(f"{fpath}:{i+1}")
    if risky_files:
        return _warn(
            f"Bare openai imports found (consider try/except for graceful fallback): "
            + ", ".join(risky_files)
        )
    return _pass("LLM imports are guarded (no bare top-level openai imports)")

def check_src_modules() -> tuple[bool, str]:
    """Verify all required src modules are present."""
    required = [
        "src/__init__.py",
        "src/extract.py",
        "src/preprocess.py",
        "src/chunker.py",
        "src/embedder.py",
        "src/index_builder.py",
        "src/retriever.py",
        "src/llm.py",
        "src/pipeline.py",
    ]
    missing = [f for f in required if not os.path.exists(f)]
    if not missing:
        return _pass(f"All {len(required)} required src modules present")
    return _fail(f"Missing src modules: {', '.join(missing)}")

def check_python_syntax() -> tuple[bool, str]:
    """Compile-check all .py files in src/ and root."""
    import py_compile

    files: list[str] = ["inference.py", "eval_script.py"]
    for root, _, filenames in os.walk("src"):
        for f in filenames:
            if f.endswith(".py"):
                files.append(os.path.join(root, f))

    errors: list[str] = []
    for filepath in files:
        if not os.path.exists(filepath):
            continue
        try:
            py_compile.compile(filepath, doraise=True)
        except py_compile.PyCompileError as e:
            errors.append(f"{filepath}: {e}")

    if errors:
        return _fail("Syntax errors found:\n" + "\n".join(f"    {e}" for e in errors))
    return _pass(f"All {len(files)} Python files pass syntax check")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BIS Hackathon Pre-Submission Validator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results",
        default="data/results.json",
        help="Path to inference output JSON to validate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"\n{BOLD}{'='*58}{RESET}")
    print(f"{BOLD}  BIS HACKATHON – PRE-SUBMISSION CHECKLIST{RESET}")
    print(f"{BOLD}{'='*58}{RESET}\n")

    checks = [
        ("inference.py exists",          check_inference_exists),
        ("inference.py CLI args",         check_inference_args),
        ("eval_script.py exists",         check_eval_script_exists),
        ("requirements.txt exists",       check_requirements_exists),
        ("README.md",                     check_readme_exists),
        ("FAISS index artefacts",         check_index_exists),
        ("sample_input.json",             check_sample_input_exists),
        ("No hardcoded paths",            check_no_hardcoded_paths),
        ("All src modules present",       check_src_modules),
        ("Python syntax valid",           check_python_syntax),
        ("LLM imports guarded",           check_no_llm_import_without_guard),
        ("Output JSON schema",            lambda: check_output_json_keys(args.results)),
    ]

    passed  = 0
    failed  = 0
    warned  = 0

    for label, check_fn in checks:
        ok, message = check_fn()
        print(message)
        if "[PASS]" in message:
            passed += 1
        elif "[FAIL]" in message:
            failed += 1
        else:
            warned += 1

    print(f"\n{'='*58}")
    print(f"  Passed : {passed}  |  Warnings : {warned}  |  Failed : {failed}")
    print(f"{'='*58}")

    if failed == 0:
        print(f"\n  {GREEN}{BOLD}✅ Ready to submit!{RESET}")
        if warned > 0:
            print(f"  {YELLOW}Review warnings above before final submission.{RESET}")
    else:
        print(
            f"\n  {RED}{BOLD}❌ Fix {failed} critical issue(s) before submitting.{RESET}\n"
            f"  {RED}Unresolved FAIL items can result in zero automated score.{RESET}"
        )

    print()
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
