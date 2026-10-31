"""Keep shared/ and each courseN/ in step.

shared/ is the single source of the code that several courses ship (common/device.py,
common/seed.py, common/linalg_tools.py, common/plotting.py, common/train_loop.py).
A path under shared/ maps to the same path under a course: shared/common/seed.py <-> course2/common/seed.py.

    python scripts/sync_shared.py check                       # what differs between shared/ and each course
    python scripts/sync_shared.py promote course1             # course1/common/* -> shared/common/*
    python scripts/sync_shared.py pull course2 common/seed.py common/device.py
    python scripts/sync_shared.py pull course3                # every file in shared/
    ... --dry-run                                             # print the plan, copy nothing

A shared file is first typed on screen in the course that teaches it, then promoted once that
course is finished. Pull it into a later course in the episode that introduces it.
"""

import argparse
import filecmp
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared"
SKIP_PARTS = {"__pycache__", ".venv", ".pytest_cache"}
SKIP_NAMES = {".gitkeep", ".DS_Store"}


def files_under(base: Path) -> list[Path]:
    if not base.exists():
        return []
    found = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.name in SKIP_NAMES:
            continue
        if SKIP_PARTS.intersection(p.relative_to(base).parts):
            continue
        found.append(p.relative_to(base))
    return found


def courses() -> list[Path]:
    return sorted(p for p in ROOT.glob("course*") if p.is_dir())


def course_dir(name: str) -> Path:
    path = ROOT / name
    if not path.is_dir():
        sys.exit(f"no such course folder: {path}")
    return path


def copy(src: Path, dst: Path, dry_run: bool) -> str:
    if dst.exists() and filecmp.cmp(src, dst, shallow=False):
        return "same"
    status = "update" if dst.exists() else "new"
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return status


def cmd_check(_args) -> int:
    shared_files = files_under(SHARED)
    if not shared_files:
        print("shared/ is empty — nothing has been promoted yet.")
    differ = 0
    for course in courses():
        for rel in shared_files:
            target = course / rel
            if not target.exists():
                continue
            if filecmp.cmp(SHARED / rel, target, shallow=False):
                print(f"same     {course.name}/{rel}")
            else:
                differ += 1
                print(f"DIFFERS  {course.name}/{rel}")
    print(f"\n{len(shared_files)} shared file(s), {differ} course copy(ies) differ")
    return 1 if differ else 0


def cmd_promote(args) -> int:
    course = course_dir(args.course)
    rels = [Path(f) for f in args.files] or [Path("common") / p for p in files_under(course / "common")]
    if not rels:
        sys.exit(f"{course.name}/common/ has no files to promote")
    for rel in rels:
        src = course / rel
        if not src.is_file():
            sys.exit(f"missing: {src}")
        print(f"{copy(src, SHARED / rel, args.dry_run):7}  {course.name}/{rel} -> shared/{rel}")
    return 0


def cmd_pull(args) -> int:
    # A later course may not have a folder yet when its first episode pulls the shared files in.
    if not re.fullmatch(r"course\d+", args.course):
        sys.exit(f"course folder names look like course2, not {args.course!r}")
    course = ROOT / args.course
    rels = [Path(f) for f in args.files] or files_under(SHARED)
    if not rels:
        sys.exit("shared/ is empty — promote from the course that wrote the files first")
    for rel in rels:
        src = SHARED / rel
        if not src.is_file():
            sys.exit(f"missing: {src}")
        print(f"{copy(src, course / rel, args.dry_run):7}  shared/{rel} -> {course.name}/{rel}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name in ("promote", "pull"):
        p = sub.add_parser(name)
        p.add_argument("course")
        p.add_argument("files", nargs="*", help="paths relative to the course folder, e.g. common/seed.py")
        p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return {"check": cmd_check, "promote": cmd_promote, "pull": cmd_pull}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
