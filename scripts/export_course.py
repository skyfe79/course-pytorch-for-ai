"""Export one course folder as a standalone repository, history included.

    python scripts/export_course.py course1 ~/export/course1
    python scripts/export_course.py course1 ~/export/course1 --verify
    python scripts/export_course.py course3 ~/export/course3 --verify --run "uv run python -m s02_setup.l02_download"

`git subtree split --prefix=courseN` keeps only the commits that touched courseN/ and makes
courseN/ the root. Every branch and tag that carries the course prefix (c1_section_..., c1_ep_012)
is recreated without it (section_..., ep_012), so a learner can check out one episode at a time.

--verify then runs, inside the exported folder, what a learner would run first:
`uv sync --locked`, a byte-compile of every .py file, and each --run command. It also fails on
imports that reach outside the course (shared, course1, course2, course3), which only work here.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTSIDE_IMPORT = re.compile(r"^\s*(?:from|import)\s+(shared|course\d+)\b", re.MULTILINE)
PATH_HACK = re.compile(r"sys\.path\.(?:append|insert)\(.*\.\.", re.MULTILINE)


def git(*args: str, cwd: Path = ROOT) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}\n{result.stderr.strip()}")
    return result.stdout.strip()


def default_prefix(course: str) -> str:
    match = re.fullmatch(r"course(\d+)", course)
    if not match:
        sys.exit(f"cannot derive a prefix from {course!r}; pass --prefix")
    return f"c{match.group(1)}_"


def list_refs(pattern: str) -> list[str]:
    out = git("for-each-ref", "--format=%(refname)", pattern)
    return [line for line in out.splitlines() if line]


def split(course: str, ref: str) -> str | None:
    try:
        return git("subtree", "split", f"--prefix={course}", ref) or None
    except RuntimeError:
        return None


def collect(course: str, prefix: str, default_branch: str) -> dict[str, str]:
    """Map exported ref name -> source ref."""
    wanted: dict[str, str] = {f"refs/heads/{default_branch}": f"refs/heads/{default_branch}"}
    for ref in list_refs(f"refs/remotes/origin/{prefix}*") + list_refs(f"refs/heads/{prefix}*"):
        name = ref.split("/", 3)[-1] if ref.startswith("refs/remotes/") else ref.removeprefix("refs/heads/")
        wanted[f"refs/heads/{name.removeprefix(prefix)}"] = ref
    for ref in list_refs(f"refs/tags/{prefix}*"):
        wanted[f"refs/tags/{ref.removeprefix('refs/tags/').removeprefix(prefix)}"] = f"{ref}^{{commit}}"
    return wanted


def check_imports(out: Path) -> list[str]:
    problems = []
    for py in sorted(out.rglob("*.py")):
        if ".venv" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="replace")
        rel = py.relative_to(out)
        for m in OUTSIDE_IMPORT.finditer(text):
            problems.append(f"{rel}: imports {m.group(1)!r}, which is not in the exported repository")
        if PATH_HACK.search(text):
            problems.append(f"{rel}: adds a parent folder to sys.path")
    return problems


def run(cmd: list[str] | str, cwd: Path) -> bool:
    print(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str)).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("course", help="course folder, e.g. course1")
    parser.add_argument("out", type=Path, help="new or empty folder for the exported repository")
    parser.add_argument("--prefix", help="branch/tag prefix to strip (default: course1 -> c1_)")
    parser.add_argument("--default-branch", default="main")
    parser.add_argument("--verify", action="store_true", help="uv sync, compile, import check, --run commands")
    parser.add_argument("--run", action="append", default=[], help="extra command to run in the export (repeatable)")
    args = parser.parse_args()

    course = args.course.strip("/")
    if not (ROOT / course).is_dir():
        sys.exit(f"no such course folder: {ROOT / course}")
    prefix = args.prefix or default_prefix(course)
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")

    staging = f"refs/export/{course}"
    exported: list[tuple[str, str]] = []
    try:
        for target, source in collect(course, prefix, args.default_branch).items():
            sha = split(course, source)
            if sha is None:
                print(f"skip     {source} (does not contain {course}/)")
                continue
            git("update-ref", f"{staging}/{target.removeprefix('refs/')}", sha)
            exported.append((target, source))
            print(f"export   {source} -> {target.removeprefix('refs/')}")
        if not exported:
            sys.exit(f"nothing to export — no ref contains {course}/")

        out.mkdir(parents=True, exist_ok=True)
        git("init", "-q", "-b", args.default_branch, cwd=out)
        git("fetch", "-q", "--update-head-ok", str(ROOT),
            f"+{staging}/heads/*:refs/heads/*", f"+{staging}/tags/*:refs/tags/*", cwd=out)
        git("checkout", "-q", "-f", args.default_branch, cwd=out)
    finally:
        for ref in list_refs(f"{staging}/"):
            git("update-ref", "-d", ref)

    branches = sum(t.startswith("refs/heads/") for t, _ in exported)
    tags = len(exported) - branches
    print(f"\n{out}: {branches} branch(es), {tags} tag(s)")

    failures = []
    problems = check_imports(out)
    for p in problems:
        print(f"IMPORT   {p}")
    if problems:
        failures.append("imports outside the course")

    if args.verify:
        if (out / "pyproject.toml").exists():
            if not run(["uv", "sync", "--locked"], out):
                failures.append("uv sync --locked")
            elif not run(["uv", "run", "python", "-m", "compileall", "-q", "-x", r"[/\\]\.venv[/\\]", "."], out):
                failures.append("compileall")
        else:
            failures.append("no pyproject.toml on the default branch")
        for cmd in args.run:
            if not run(cmd, out):
                failures.append(cmd)

    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print("\nOK. To publish:\n"
          f"  git -C {out} remote add origin <learner repository url>\n"
          f"  git -C {out} push origin --all && git -C {out} push origin --tags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
