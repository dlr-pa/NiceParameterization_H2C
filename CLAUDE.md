# CLAUDE.md

Guidance for working in this repository. For project overview, installation and usage, see `README.md`.

## Layout (non-obvious points)

- `WeightsAndScales/` has one subfolder per network: `ReducedNet/`, `FullNet/`, `ClassificationNet/`. File names keep their `_redParams`, `_allParams` and `_classification` suffixes.
- `tests/` is public. The README documents it under Installation ("Running the tests"); keep that section in sync if its usage changes.

## Conventions

- Numerical output must not change unless a change is explicitly requested.
- The weight loader resolves `WeightsAndScales/` relative to `NiceParameterization.py`. Do not reintroduce working-directory-relative paths.
- Network functions (`NumberIceParticles_BASE`, `Classification`) work on a copy of their input. Keep it that way.
- Optional inputs must be scalars or shape `(nr_samples, 1)`; the check lives in `_check_optional_input_shape`.
- Expected example values live only in the `check_against_documented` calls in `ExampleUses.py`. Do not add a second copy in comments.
- Line endings: `NiceParameterization.py` and `ExampleUses.py` use CRLF; keep them that way when editing. `README.md` and `tests/` use LF.

## Git

- Commit only when asked. Do not push unless explicitly asked. `.claude/settings.json` denies `git push`, `git fetch` and `git pull`, so pushes need to be run by the user.
- Commit messages end with the `Co-Authored-By` trailer for the model in use.

## Status (as of 2026-11-12)

- Local `main` is in sync with `origin/main` (`7a234b8`): no unpushed commits.
- `tests/` is tracked in git and on `origin/main`. `requirements.txt` holds NumPy (runtime) and pytest (tests); the README installs both with `pip install -r requirements.txt`.
