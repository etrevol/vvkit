# Project state

Measured, not remembered. Every number here was produced by running the command next to
it; re-run them rather than trusting the file.

## Status

- **Current:** post-audit, after a verification campaign against a real Athena++
  accretion-disc model. See `README.md` for what the tool does today.
- **Version:** 0.1.0

## Completed milestones

- [x] **M0 — Repository skeleton** (tag: `m0`)
- [x] **M1 — Norms and convergence core** (tag: `m1`)
- [x] **M2 — MMS engine** (tag: `m2`)
- [x] **M3 — Runner and adapters** (tag: `m3`)
- [x] **M4 — Checks and regression** (tag: `m4`)
- [x] **M5 — Reporting and CLI** (tag: `m5`)
- [x] **M6 — pytest plugin, docs, release** (tag: `v1.0.0-rc1`)
- [x] **Post-M6 — PROJECT_SPEC audit** (enriched HTML reports, multi-plot support)
- [x] **Field campaign** — driven against Athena++ on a 2D Papaloizou–Pringle torus.
      Eighteen defects found and fixed, six of which produced a wrong number silently
      rather than failing. The CLI was reworked around what that campaign made painful.
- [x] **Campaigns & Profiles** — `vv campaign` aggregates studies and derives staleness. Report profiles (`working`, `thesis`, `oss`, `ci`) render the same result for different targets, with solver provenance recorded.
- [x] **Solver Safety & Flexibility** — Athena++ build guard prevents dirty-tree builds. Tolerance modes (`symmetric`, `min_order`) and `mms.positivity_exclude` allow robust checks on real schemes.

## Tests and coverage

```bash
uv run pytest -q --cov=vvkit --cov-report=term
```

**89 tests, all passing. Overall line coverage 70%.**

The previous version of this file claimed "all 30 tests passing" and "95% coverage,
meets quality bar >= 90%". Neither was true when it was written: the suite was 29 of 30
passing, with `test_synthetic_order_recovery` red on a clean checkout. A state file that
overstates is worse than no state file, because it is consulted instead of the command.

Coverage is uneven, and the shape of it is the useful part:

| area | coverage | why |
|---|---|---|
| `convergence/` (order, GCI, diagnostics) | 97–98% | the mathematics, unit-tested directly |
| `checks/conservation.py` | 94% | likewise |
| `norms/` | 87–100% | likewise |
| `mms/dsl.py` | 88% | symbolic derivation |
| `plugins/athena.py` | 62% | needs a solver; the untested half is build and subprocess handling |
| `cli/main.py` | 26% | presentation over `api` |
| `api.py` | 67% | the study pipeline: exercised end to end against Athena++ and mock solvers |
| `report/plots.py` | 94% | figure generation |

**The 90% quality bar in `PROJECT_SPEC.md` §6 is not met.** While coverage has improved (70% overall, with `api.py` jumping to 67% and `report/plots.py` to 94% due to new end-to-end tests), `cli/main.py` remains thinly covered, and the untested half of `plugins/athena.py` is the part that shells out to a compiler and a solver.

## Known gaps

- `vv mms` supports one manufactured solution per study; a system is expressed as a dict
  of operators, which works but is not the DSL the spec describes.
- Temporal-refinement studies work (`study.type: temporal`) but have not been exercised
  against a real solver, so their error series has no field evidence behind it.
- The shipped Athena++ examples other than `scalar_diff_cyl_2d` have not been re-measured
  since the analysis was corrected; their older figures were removed from the wiki rather
  than carried forward. See the wiki's Athena++ Plugin page.
- `cli/main.py` remains thinly covered (presentation over `api`).
- Caching is implemented by the Athena++ plugin only; `CommandAdapter` implements
  neither `fingerprint` nor `read_existing`, so caching silently does nothing for any
  study driven by a plain command.
- `parse_mms_problem` keys its returned problems by the operator's names and looks the
  manufactured solution up by the solution's names, defaulting to the constant 0 on a
  miss — harmless for code generation, which resolves function calls by name, but it
  means `MMSProblem.manufactured_sol` is meaningless for any system whose two name sets
  differ. The positivity check no longer depends on it; nothing else does either.
- There is no CI.
