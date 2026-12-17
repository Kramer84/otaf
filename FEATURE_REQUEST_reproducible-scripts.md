# Feature request: reproducible study scripts

From a review of all repos, 2026-12-17. Delete this file in the commit that completes it.

## Why

The scripts in `scripts/` produce published numbers, but `uv.lock` is git-ignored, so the exact package versions are not recorded. `scripts/ex1_surrogate_study/queue{1,2,3}.sh` contain an absolute home path and work on one machine only.

## Asks, in order

1. **Track `uv.lock`** (remove it from `.gitignore`). It does not affect users who install the library.
2. **Make the three scripts relative** to their own location (`cd "$(dirname "$0")/.."`).

## Done when

`git grep /home/ -- '*.sh'` finds nothing and `uv sync --frozen` works from a clean clone.
