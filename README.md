# PyTorch: From Math to Models — instructor repository

Three courses share this repository. Each `courseN/` is an independent uv project; learners get one
course at a time through `scripts/export_course.py`.

```
shared/common/        single source of code that more than one course ships
course1/              Foundations: Tensors to a Digit Recognizer        branches c1_section_*, tags c1_ep_*
course2/              Deep Learning in Practice                         branches c2_section_*, tags c2_ep_*
course3/              Sequence Models Mastery                           branches c3_section_*, tags c3_ep_*
scripts/sync_shared.py    shared/ <-> courseN/
scripts/export_course.py  courseN/ -> standalone learner repository (history, branches and tags kept)
```

## Rules

1. Every course has its own `pyproject.toml`, `uv.lock` and `.gitignore`. No shared virtual environment, no uv workspace.
2. Run everything from inside the course folder: `cd course1 && uv run python -m s02_setup.l05_first_run`.
   Course code never imports `shared` or another `courseN`.
3. Test the export, not just this repository:
   `python scripts/export_course.py course3 /tmp/course3 --verify`.

## Shared code

A shared file is first written in the course that teaches it (`course1/common/seed.py`), promoted when
that course is finished, and pulled into a later course in the episode that introduces it.

```bash
python scripts/sync_shared.py promote course1
python scripts/sync_shared.py pull course2 common/device.py common/seed.py
python scripts/sync_shared.py check
```

## Datasets

Course 1 commits its datasets (`course1/data/`, MNIST and Fashion-MNIST, sources in
`course1/data/README.md`) along with its training outputs (`course1/outputs/`, `course1/checkpoints/`),
so learners on `main` can run everything without downloading. The episode tags were cut before
these files were committed, so checking out a tag removes them; `course1/README.md` shows how to restore
`data/` from `main` with `git restore --source=main --worktree -- data`. Course 3 downloads Tiny Shakespeare
(https://github.com/karpathy/char-rnn, `data/tinyshakespeare/input.txt`) and NSMC
(https://github.com/e9t/nsmc) with its own `data/download.py`.
