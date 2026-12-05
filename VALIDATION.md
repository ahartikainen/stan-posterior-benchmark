# Validation status

Local infrastructure tests: `python -m pytest -q` -- 8 passed (2026-12-05, Linux, Python 3.13 environment).

- PosteriorDB fixture: linked/shared reference draws, data/source hashes, missing-reference selection.
- Chain/draw shape and parameter-name normalization.
- Deterministic plan, replicates and shard identities.
- Actual ArviZ summaries on synthetic IID draws, intentionally shifted means, missing/nonfinite reference variables and constants.
- Native CSV parsing and CmdStan argument construction (not actual CmdStan execution).
- Simulated backend success/failure, stage checkpointing, CSV/JSON aggregation and missing-artifact reconciliation.
- Process timeout and successful subprocess cleanup on Linux.

JavaScript: `npm run check` -- passed syntax checks for the three site modules.

Native builds: NOT RUN. Network access for cloning GitHub repositories is unavailable in this execution environment. Branch source documentation and interface files were reviewed, but compiler/package compatibility, actual PosteriorDB sampling, Windows process-tree termination, macOS runners and GitHub Pages deployment require the first Actions smoke run. D3 is vendored on the Actions runner (or with `npm install` / `npm run vendor` locally); npm package installation and browser rendering have not been verified here. No performance or reference-accuracy results have been fabricated.

First CI checks: smoke on all 9 platform/engine combinations; inspect each setup.log and any worker/compiler logs. Compare successful native results with reference; check that each sample array and sampler statistic has exactly 4 chains x 500 retained draws, and inspect cold compilation. Only then run standard/full. Do not infer native performance from the fixture tests.
