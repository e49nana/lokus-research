# Contributing

This is a solo research repo, but the workflow is written down so future
contributors (or my future self) can pick it up cleanly.

## Ground rules

- Parameters for any strategy under test are **frozen before touching data**.
  Any hypothesis that emerges from looking at test-fold data must be
  validated on a fresh, previously-unseen slice — never on the same folds
  where it was noticed.
- Every new strategy ships with at least three baselines (Random
  calibrated, one dumb-domain, one strategy-specific comparison) and is
  compared under a Bonferroni-corrected multi-baseline test.
- The sealed holdout (2024-07 to 2025-07) is opened at most once per
  candidate. Every look at the holdout burns a fraction of its validity.

## Branch naming

- `phase-Xy-descriptor` for research phases (e.g. `phase-2b-narrow-range`)
- `fix/short-description` for bug fixes
- `docs/short-description` for documentation-only changes

## Commit messages

Format: `<type>: <what changed>`. Types used in this repo:
- `feat` — new capability
- `fix` — bug fix in existing code
- `test` — tests only
- `docs` — documentation only
- `chore` — tooling, configs, non-source housekeeping
- `refactor` — structural change with no behavioral change

## Tests

Run `make test` before every commit. The suite is fast (~8s for 428
tests). Adding features without tests is not accepted, including for
one-off research modules.

## Data

Never commit raw Parquets, processed frames, or Databento credentials.
The `.gitignore` covers `data/raw/`, `data/processed/`, and the standard
notebook checkpoints.
