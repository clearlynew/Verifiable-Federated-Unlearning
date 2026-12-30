#!/usr/bin/env python
"""Safety checks to run before every commit (standard library only).

    python tools/preflight.py --staged     check exactly what is staged for commit
    python tools/preflight.py              check every tracked file as it is on disk
    python tools/preflight.py --tests      also run every test suite (can be combined with --staged)

Prints PASSED or FAILED and exits 0 or 1.  FAIL lines must be fixed; WARN lines are for a human to read.

Checks: empty files, forbidden files (archives, handoffs, caches, run outputs), oversized files, Python that
does not compile, broken notebooks, swapped READMEs, changed CrowdGuard normalization constants, a moved
CrowdGuard/ or Unlearning/ folder, and staged edits to files the owner asked to leave alone.

With --staged the content is read from the git index, not from disk, so a file that is empty in the commit but
fine in the working folder is still caught.
"""

import argparse
import ast
import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 50 * 2**20                  # GitHub refuses 100 MB; nothing here should come close
MAX_NOTEBOOK_BYTES = 5 * 2**20          # larger than this means saved outputs
ALLOWED_PT = {"CrowdGuard/warm_ckpts/warm_seed10.pt", "CrowdGuard/warm_ckpts/warm_seed42.pt"}
FORBIDDEN = [
    (r"(^|/)desktop\.ini$", "Windows desktop.ini"),
    (r"(^|/)__pycache__/|\.pyc$", "Python cache"),
    (r"\.(zip|tar|gz|tgz|7z|rar)$", "archive"),
    (r"(^|/)warm_ckpnts/", "misspelled warm_ckpnts/ folder"),
    (r"(^|/)(wu_runs|outputs|outputs_smoke|pipeline_runs)/", "run outputs"),
    (r"(^|/)\.venv/", "virtual environment"),
    (r"(^|/)(\.env|credentials\.json|kaggle\.json)$", "possible secret"),
]
OWNER_SAID_LEAVE = {
    "CrowdGuard/handoff_files_v1/RESULTS_V1.md": "stale on purpose, must not be edited",
    "CrowdGuard/CrowdGuardClientValidation.py": "the owner's local edit, to be left uncommitted",
}
ROOT_README_TITLE = "# Verifiable Federated Unlearning"
CONSTANTS = {"MEAN": [0.4914, 0.4822, 0.4465], "STD_DEV": [0.2023, 0.1994, 0.2010]}
# (suite, number of tests, needs OpenFL)
SUITES = [
    ("CrowdGuard/test_handoff_utils.py", False),
    ("CrowdGuard/test_validate_handoff.py", False),
    ("CrowdGuard/test_aggregation_modes.py", False),
    ("CrowdGuard/test_warm_start.py", True),
    ("CrowdGuard/test_two_phase_flow.py", True),
    ("Unlearning/test_wu_unlearning.py", False),
    ("Verification/test_verification.py", False),
    ("tools/test_preflight.py", False),
]


def git(*args, root=ROOT):
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=root, capture_output=True, check=True).stdout


def list_files(staged, root=ROOT):
    args = ["diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z"] if staged else ["ls-files", "-z"]
    return [f for f in git(*args, root=root).decode("utf-8").split("\0") if f]


def read_file(path, staged, root=ROOT):
    """File content as bytes; None if a tracked file is missing from disk."""
    if staged:
        return git("show", f":{path}", root=root)
    full = Path(root) / path
    return full.read_bytes() if full.is_file() else None


# ---------------------------------------------------------------------------
# content checks: each returns a list of problems
# ---------------------------------------------------------------------------

def check_python(path, data):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(data, path, "exec")
    except (SyntaxError, ValueError) as err:
        return [f"does not compile: {err}"]
    return []


def notebook_code(source):
    """Notebook code with IPython-only lines (!cmd, %magic, and their continuations) replaced by `pass`."""
    out, continuing = [], False
    for line in source.split("\n"):
        stripped = line.lstrip()
        if continuing or stripped.startswith(("!", "%")):
            out.append("" if continuing else line[:len(line) - len(stripped)] + "pass")
            continuing = line.rstrip().endswith("\\")
        else:
            out.append(re.sub(r"=\s*[!%].*$", "= None", line) if re.match(r"\s*[\w, ]+\s*=\s*[!%]", line) else line)
    return "\n".join(out)


def check_notebook(path, data):
    try:
        nb = json.loads(data.decode("utf-8"))
        cells = nb["cells"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as err:
        return [f"not a valid notebook: {type(err).__name__}: {err}"]
    problems = [] if cells else ["notebook has no cells"]
    if len(data) > MAX_NOTEBOOK_BYTES:
        problems.append(f"notebook is {len(data) / 2**20:.1f} MB: saved with outputs? clear them")
    for i, cell in enumerate(cells):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or source.lstrip().startswith("%%"):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(notebook_code(source), f"{path}[cell {i}]", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except (SyntaxError, ValueError) as err:
            problems.append(f"cell {i} does not compile: {err}")
    return problems


def check_constants(data):
    found = {}
    for node in ast.walk(ast.parse(data)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in CONSTANTS:
            numbers = [n.value for n in ast.walk(node.value) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
            found.setdefault(node.targets[0].id, numbers)
    return [f"{name} is {found.get(name)}, expected {want}; every existing result depends on it"
            for name, want in CONSTANTS.items() if found.get(name) != want]


def check_files(files, staged, root=ROOT):
    """Return (failures, warnings), each a list of 'path: problem'."""
    fails, warns = [], []
    for path in files:
        data = read_file(path, staged, root)
        if data is None:
            warns.append(f"{path}: tracked but missing on disk")
            continue
        for pattern, what in FORBIDDEN:
            if re.search(pattern, path, re.IGNORECASE):
                # already-tracked leftovers are reported, only newly staged ones block a commit
                (fails if staged else warns).append(f"{path}: {what} must not be committed")
        if path.lower().endswith((".pt", ".pth")) and path not in ALLOWED_PT:
            fails.append(f"{path}: only the two warm checkpoints may be committed as .pt files")
        if not data.strip() and Path(path).name not in ("__init__.py", ".gitkeep"):
            fails.append(f"{path}: file is empty")
            continue
        if len(data) > MAX_BYTES:
            fails.append(f"{path}: {len(data) / 2**20:.0f} MB is too large for the repository")
        if path.endswith(".py"):
            problems = check_python(path, data)
            if path == "CrowdGuard/cifar10_crowdguard.py" and not problems:
                problems += check_constants(data)
            fails += [f"{path}: {p}" for p in problems]
        elif path.endswith(".ipynb"):
            fails += [f"{path}: {p}" for p in check_notebook(path, data)]
        elif path == "README.md":
            if not data.decode("utf-8", "replace").lstrip("\ufeff\r\n ").startswith(ROOT_README_TITLE):
                fails.append(f"{path}: the root README must stay the project overview ('{ROOT_README_TITLE}...')")
        elif path in ("CrowdGuard/README.md", "Unlearning/README.md", "Verification/README.md"):
            if data.decode("utf-8", "replace").lstrip("\ufeff\r\n ").startswith(ROOT_README_TITLE):
                fails.append(f"{path}: this is the root README, in the wrong folder")
        if staged and path in OWNER_SAID_LEAVE:
            fails.append(f"{path}: {OWNER_SAID_LEAVE[path]}")
    return fails, warns


def check_layout(root=ROOT):
    needed = ("CrowdGuard/cifar10_crowdguard.py", "CrowdGuard/handoff_utils.py", "Unlearning/wu_unlearning.py")
    return [f"{p}: missing; CrowdGuard/ and Unlearning/ must stay side by side" for p in needed
            if not (Path(root) / p).is_file()]


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def run_suite(path, needs_openfl):
    """Return (path, status, detail); status is ok, FAIL or not run."""
    full = ROOT / path
    if not full.is_file():
        return path, "not run", "file not in this checkout"
    start = time.time()
    proc = subprocess.run([sys.executable, "-B", full.name], cwd=full.parent, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    text = proc.stdout + proc.stderr
    ran = re.search(r"^Ran (\d+) tests?", text, re.MULTILINE)
    skipped = re.search(r"skipped=(\d+)", text)
    n, k = int(ran.group(1)) if ran else 0, int(skipped.group(1)) if skipped else 0
    took = f"{time.time() - start:.0f}s"
    missing = re.search(r"^(?:ModuleNotFoundError|ImportError): (.*)$", text, re.MULTILINE)
    if needs_openfl and ((not ran and missing) or (ran and k == n)):
        return path, "not run", "OpenFL cannot be imported here (it does not work on Windows; use Linux, WSL or Kaggle)"
    if proc.returncode == 0 and n:
        return path, "ok", f"{n - k} passed" + (f", {k} skipped" if k else "") + f" ({took})"
    return path, "FAIL", "\n".join(text.strip().splitlines()[-15:])


def run_tests():
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda s: run_suite(*s), SUITES))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staged", action="store_true", help="check the staged content only")
    parser.add_argument("--tests", action="store_true", help="also run the test suites")
    args = parser.parse_args(argv)

    files = list_files(args.staged)
    fails, warns = check_files(files, args.staged)
    fails += check_layout()
    print(f"checked {len(files)} {'staged' if args.staged else 'tracked'} file(s)")
    if args.staged and not files:
        warns.append("nothing is staged")
    not_run = 0
    if args.tests:
        for path, status, detail in run_tests():
            print(f"  {status:<8} {path}: {detail}")
            not_run += status == "not run"
            if status == "FAIL":
                fails.append(f"{path}: tests failed")
    for w in warns:
        print("WARN ", w)
    for f in fails:
        print("FAIL ", f)
    if fails:
        print(f"\nFAILED: {len(fails)} problem(s)")
        return 1
    print("\nPASSED" + (f" ({not_run} test suite(s) could not run here, see above)" if not_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
