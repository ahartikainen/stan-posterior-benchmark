# Stan Posterior Benchmark

Cross-platform performance, numerical accuracy and regression benchmarks for PyStan 2, PyStan 3/httpstan and CmdStan using PosteriorDB, ArviZ and interactive D3.js dashboards.

**Dashboard:** [ahartikainen.github.io/stan-posterior-benchmark](https://ahartikainen.github.io/stan-posterior-benchmark/) (available after the first published workflow).

**Suggested repository:** `ahartikainen/stan-posterior-benchmark` (public).

## Quick start

Extract the archive and open its `stan-posterior-benchmark` folder. Create an empty public GitHub repository of the suggested name, then push the files. Alternatively, with authenticated GitHub CLI:

```bash
git init -b main
git add .
git commit -m "Initialize cross-platform PosteriorDB benchmark"
gh repo create ahartikainen/stan-posterior-benchmark --public --description "Cross-platform performance, numerical accuracy and regression benchmarks for PyStan 2, PyStan 3/httpstan and CmdStan using PosteriorDB, ArviZ and interactive D3.js dashboards." --source . --remote origin --push
```

In Settings > Pages, choose **GitHub Actions** as the source. In Actions > **PosteriorDB benchmark**, select Run workflow on `main`, profile `smoke`, repeats `1`, Windows profile `official`, publish `true`. This produces the initial real dashboard. The independent **Benchmark infrastructure tests** workflow also runs on pushes and pull requests.

After confirming all nine engine/OS combinations work, run `standard` with 1 or 3 repeats. Use `full` for exhaustive coverage. Each run takes the branch heads at planning time, not whatever branch head happens to exist when individual runner jobs start.

```bash
gh workflow run benchmark.yml -f profile=smoke -f repeats=1 -f publish=true
# Select a single case or family (glob, not a regular expression):
gh workflow run benchmark.yml -f profile=standard -f case_filter='eight_schools-*' -f repeats=3 -f publish=false
```

For runs started with the new artifact protocol, use **Re-run failed jobs** or rerun a specific failed shard. The immutable plan `plan-<run_id>` locks the source commits, seeds, settings and matrix for the lifetime of the run. Each shard uploads `result-<run_id>-<execution_attempt>-<job_id>`; aggregation downloads artifacts serially with pagination and rate-limit retries, choosing the newest available whole shard per job. A retry with an artifact replaces that entire shard, even if it is partial; a retry without an artifact leaves the earlier available shard selected. Missing tasks remain visible, and invalid artifacts block publication. `artifact-selection.json` and `jobs.csv` record the exact artifact and execution attempt selected. Model compilation/sampling/diagnostic failures remain benchmark data; failed setup or an incomplete shard also makes the GitHub job fail so it can be rerun.

The permanent workflows are `ci.yml` (push/PR infrastructure tests), `benchmark.yml` (native benchmarking), and `aggregate-benchmark.yml` (shared aggregation and Pages publishing). To rebuild the site without sampling, manually run **Aggregate benchmark (no sampling)** with the original workflow run ID, attempt `0` for latest, and explicitly enable `publish` if desired. This uses the original benchmark code and source manifest, not moving branches. Runs created with the earlier attempt-specific plan format still need the legacy recovery workflows; GitHub reruns also use the original workflow commit. Keep the legacy workflows until no further repair of those runs is needed.

Publishing replaces the latest Pages site; earlier CSVs, logs and site snapshots remain as Actions artifacts for 90 days (subject to repository retention policy). Publishing a filtered smoke run also replaces the last published site, so use `publish=false` for investigations. Source files live in `docs/`; the workflow generates `docs/data/` and deploys the entire directory via Pages Actions. Generated results are not automatically committed to Git history. Download the `site-*` artifact to preserve or commit a particular snapshot if desired.

## Source configuration

`config.json` is the authoritative source of branches, profiles, thresholds, model exclusions, and overrides. The planner locks these sources to exact commit SHA values; setting an optional `sha` on an entry pins it instead of resolving the branch head.

| Engine / dependency | Repository | Branch |
|---|---|---|
| Rewritten PyStan 2 | [ahartikainen/pystan2](https://github.com/ahartikainen/pystan2/tree/restructure) | `restructure` |
| Native httpstan | [ahartikainen/httpstan](https://github.com/ahartikainen/httpstan/tree/support/windows) | `support/windows` |
| PyStan 3 frontend for httpstan | [stan-dev/pystan](https://github.com/stan-dev/pystan/tree/main) | `main` |
| Native CmdStan | [ahartikainen/cmdstan](https://github.com/ahartikainen/cmdstan/tree/feature/windows-portable-toolchain) | `feature/windows-portable-toolchain` |
| PosteriorDB | [stan-dev/posteriordb](https://github.com/stan-dev/posteriordb) | `master` |

PyStan 2 and PyStan 3 both have distribution name `pystan` and must **not** be installed in the same interpreter. Jobs use independent GitHub hosted machines, one engine per job. On Linux and macOS, compile with GCC or Apple Clang respectively; Windows uses native clang-cl/MSVC SDK support. CmdStan is invoked directly as a native executable, not through CmdStanPy. httpstan is built from the locked source as a wheel and installed alongside the compatible locked PyStan 3 frontend; no stock PyPI httpstan fallback. CmdStan uses the stanc release tag matching its declared version, not nightly. The three engine branches may use different Stan/Stan Math versions, so they are not presumed to be identical numerical implementations.

### Operating systems and Windows profiles

- `ubuntu-24.04` (x86-64)
- `windows-2022` (x86-64)
- `macos-15-intel` (x86-64)

Python 3.12 throughout. The macOS Intel runner is intentional to compare the same architecture and use the supported native stanc binary. ARM64 is not validated. Change runner labels and workflow architecture deliberately if adding it.

`official` uses the runner-installed toolchain and is the default. `portable` selects the forks' portable toolchain for PyStan 2 and CmdStan and the portable httpstan runtime toolchain (wheel build still uses the installed Visual Studio environment). Review the applicable Microsoft SDK/Build Tools terms first. Only if you accept those terms, set repository variable `BENCH_ACCEPT_MSVC_LICENSE` to `yes` under Settings > Secrets and variables > Actions > Variables. Without this explicit opt-in, portable setup is recorded as a failure. No private credentials or PAT needed. Native build scripts and dependencies are executable third-party code; use isolated hosted runners, and review the pinned source before benchmarking untrusted forks.

## What runs

A case is a PosteriorDB **model-data pair**, not just a Stan source filename. The database metadata identifies the Stan file, data ZIP, and reference posterior name (some cases share a reference). Model/data/reference SHA-256 hashes are included in the manifest and checked before use. Source is not rewritten to make older models compile. Missing Stan or data files are excluded with recorded reasons. Models lacking references can still be timed and checked for diagnostics, but cannot receive a reference accuracy pass.

| Profile | Selection | Warmup / retained draws per chain | Chains |
|---|---|---:|---:|
| `smoke` | Up to 3 reference cases, preferably centered/noncentered eight schools plus a small distinct model | 500 / 500 | 4 |
| `standard` | Up to 30 reference cases spread across approximate dimension/data size | 1,000 / 1,000 | 4 |
| `full` | All available Stan/data pairs, including those without reference draws | 1,000 / 1,000 | 4 |

A case filter overrides the profile's selection limit/reference-only requirement but preserves its draw budget. `repeats` is 1–5, each with a distinct deterministic seed. Same case/repeat uses the same seed across OS/engines; this does not imply identical random streams. Default metric diagonal Euclidean NUTS, adapt_delta 0.9, max_treedepth 10, four parallel chains, one Stan thread per chain, build jobs 2. Library-specific initialization, adaptation and build defaults are intentionally retained. The model override map can increase warmup/draws or timeout for difficult cases:

```json
"case_overrides": {
  "eight_schools-eight_schools_centered": {
    "warmup": 2000,
    "draws": 2000,
    "adapt_delta": 0.99,
    "timeout_minutes": 60
  }
},
"exclude": {
  "example-case": "Documented reason for exclusion"
}
```

The 4,000-scalar analysis cap prioritizes reference parameters, then remaining outputs. Any omitted reference scalars are reported explicitly and prevent a full pass. No-reference cases with truncated scalar coverage are marked partial. All retained chains are preserved in analysis. Full profile with repeated large models can be very expensive; use targeted filtered runs, more shards, and review runner limits.

## GitHub Actions architecture

```text
plan: resolve source SHAs, catalog cases, assign cost-balanced shards
  |
  +-- Linux   x {PyStan 2, httpstan, CmdStan} x shards
  +-- Windows x {PyStan 2, httpstan, CmdStan} x shards
  +-- macOS   x {PyStan 2, httpstan, CmdStan} x shards
  |      setup once per shard; fresh subprocess per model/repeat
  |      results + logs uploaded even after ordinary failures
  v
aggregate: reconcile manifest against all available artifacts
  |        compare reference + cross-OS and cross-engine peers
  |        classify failures and generate CSV/JSON + Actions summary
  v
publish: deploy docs/ with local D3.js to GitHub Pages
```

Default target is 4 tasks per shard, with no more than 240 total matrix jobs (GitHub's limit is 256), and at most 9 concurrently. For the standard 30-case single-repeat run, that is 8 shards x 9 engine/OS combinations = 72 jobs. Model timeout defaults to 35 minutes including analysis; shard budget 210 minutes after setup. Native setup has a 120-minute subprocess cap; matrix jobs have a 360-minute limit. A killed runner can prevent artifact upload; aggregation generates a missing row for every expected task without a valid result. `fail-fast: false` and `always()` keep ordinary model/job failures from cancelling other comparisons. The critical planning step must succeed, and manually cancelled workflows are not published. Setup failures emit rows for all planned tasks in the shard; budget exhaustion does likewise. An explicit error status is data, not a silent skip.

Each worker checkpoints its current stage and stage timers. Supervisor attempts process-tree termination on timeout (including native C++ processes), records process wall time and peak sampled RSS, and saves logs and partial results. The aggregate verifies identity, settings, and expected tasks against the plan, rejects duplicates, and annotates likely failure category and whether other platforms/engines pass. These are diagnostic hints, not automatic proof of root cause. Native failure logs are available in shard artifacts. A process killed mid-stage has no completed timer for that stage, rather than a misleading zero.

## Timing and comparability

| Metric | Measurement boundary |
|---|---|
| `setup_s` | Source checkout, dependency installation, native library/toolchain preparation; once per shard, outside per-model timings |
| `data_s` | Model/data integrity validation and data load |
| `import_s` | Fresh-process import of PyStan 2 or PyStan 3/httpstan; unavailable for the native CmdStan CLI |
| `compile_s` | Cold model-level compilation API call (shared prepared native components allowed); PyStan 3's call includes data binding, CmdStan adapter also writes JSON |
| `sample_s` | Wall time of all chains, including warmup; CmdStan includes launching executable and writing CSV |
| `warmup_chain_max_s`, `sampling_chain_max_s` | Maximum internal per-chain times as exposed in CmdStan CSV comments; missing where unsupported |
| `extract_s` | Extract and normalize draws, including CmdStan CSV parsing |
| `inference_s` | Sampling + extraction |
| `pipeline_s` | Import + compile + sample + extract; native import not applicable |
| `analysis_s` | Reference read, ArviZ summaries, diagnostic and accuracy checks |
| `process_wall_s` | Entire worker subprocess (including Python startup) |
| `peak_tree_rss_mib` | Approximate peak sum of process-tree RSS, sampled every 250 ms; shared pages may be counted multiple times |
| `ess_bulk_min_per_s` | Minimum bulk ESS / complete sampling wall time |

PyStan2 model-specific build caches are cleared; httpstan gets a fresh dedicated model cache (the worker redirects only its appdirs cache, also in spawn children); CmdStan uses a new model path. Toolchain libraries/PCH may remain prepared. Per-engine compile semantics and flags differ. Do not compare setup time to model compile time, or mistake these API timings for pure kernel time. Repeat medians and ranges are reported; failed attempts remain visible, and timing medians only include completed relevant stages. Speed ratios use same OS/model and only fully passed groups. GitHub hardware, load, runner image, compiler and Stan version may differ; performance comparisons are end-to-end stack measurements, not controlled causal OS effects. The metadata includes CPU, architecture, RAM, Python, actual package versions, source/submodule hashes where available, compiler and stanc version/hash, and installed packages. Some dependency downloads follow upstream build scripts rather than a complete transitive lock; version/hash recording is not bit-for-bit reproducibility.

## Statistical validation with ArviZ

The benchmark uses ArviZ 1.1's chain-aware DataTree interface for rank-normalized split R-hat, bulk/tail ESS, MCSE of means and SDs, and E-BFMI. Scalar posterior summaries include mean, SD and 5/50/95% quantiles. Constants are handled explicitly. Reference summaries preserve their original chain boundaries. Sampler stats are checked for divergences, treedepth saturation and missing/nonfinite diagnostics. Draw arrays always use `(chain, draw)` per scalar. CmdStan dot indices and bracket notation normalize to the same one-based names. The httpstan adapter uses the pinned frontend Fit draw storage to preserve chain identity.

Default screening thresholds (configurable): R-hat <= 1.01, minimum bulk/tail ESS >= 400, E-BFMI >= 0.3, zero divergent transitions, maximum tree depth hits <= 1%. A constant scalar does not receive fictitious ESS or R-hat. Missing required diagnostics cannot pass. For reference-named scalar quantities, compare mean and SD difference in units of reference SD and compute a normal-approximation statistic using the two MCSEs. Holm adjustment at familywise alpha 0.01 across all compared mean/SD tests. A mismatch requires rejection and a practical difference > 0.10 reference SD for mean or > 0.15 for SD. A 5/50/95% quantile shift > 0.25 reference SD, or missing MCSE, is an accuracy warning. Missing reference quantities and nonfinite values are explicit failures; no reference means not validated. Near-constant or poorly estimated reference quantities deserve review. R-hat/ESS on the reference are recorded but are not an independent certificate of reference truth.

Cross-OS comparisons (same engine) and cross-engine comparisons (same OS) for each paired repeat use common scalar summaries and conservative combined MCSE (sum rather than quadrature due to unknown dependence from shared seeds). Peer disagreements are advisory and reported separately. Reference accuracy and sampler diagnostics remain separate fields even when one status takes precedence. Strong diagnostic warnings and small reference sample sizes reduce confidence in accuracy conclusions. A pass means no configured marginal screen flagged; it does not demonstrate joint distribution equivalence, exact reproducibility, or mathematical correctness. For a flagged case, repeat independently with increased draw budget, compare joint derived quantities/model-specific invariants and inspect traces if needed. Raw posterior draws are not retained by default to bound artifacts and site size.

## Dashboard and outputs

The model page has a filterable, readable compile/sampling/accuracy matrix, sortable per-OS timings, and expandable model details with parameter summaries, captured error tails, triage hints and peer comparisons. The Visualizations page has log-scale timing plots, speed relative to CmdStan, minimum ESS/sec vs standardized mean error, R-hat vs ESS and per-parameter reference/estimated posterior interval comparison. Charts support model, engine, OS, timing-phase and quality filters. Per-model JSON is fetched only on demand; the main page reads a compact overview, table rows are incrementally rendered, and chart plots cap the visible parameter count. D3 7.9.0 is copied from npm at build time, not fetched from a CDN at runtime.

| Output in `docs/data/` | Contents |
|---|---|
| `metadata.json` | Run date (UTC), ID/attempt, branch + SHA, versions, job metadata, counts and artifact errors |
| `plan.json` | All planned tasks, settings, hashes, source commits and excluded cases |
| `results.csv` | One row per expected case/OS/engine/repeat (including missing results) |
| `model_summary.csv` | One row per model/OS/engine, counts, median timings, diagnostic and accuracy summaries |
| `parameters.csv` | Per-attempt scalar statistics, reference statistics, adjusted rejection flags and errors |
| `peer_comparisons.csv` | Paired same-OS engine and same-engine OS comparisons |
| `excluded.csv` | All cases not selected, reasons and metadata |
| `jobs.csv` | Setup/runner/library/compiler metadata and selected execution attempt/artifact |
| `artifact-selection.json` | Selected shard artifacts, execution attempts, missing shards and aggregation provenance |
| `cases/<id>.json`, `cases/<id>.csv` | Lazy per-model detail and scalar download |
| `overview.json`, `summary.md` | Compact dashboard overview and Actions summary |

The `result-*` artifacts contain stage results and per-task logs; `summary-*` contains consolidated data; `site-*` contains the complete static website. If the site grows beyond GitHub Pages or artifact size limits, use targeted runs and retain large CSV artifacts separately. Latest published Pages results are accessible directly, without a Python server or external service.

## Local development

Use one clean virtual environment per engine. Do not run multiple setup commands for different engines in the same environment. Infrastructure tests don't install Stan or need internet:

```bash
python -m pip install -r requirements-ci.txt
python -m pytest -q
npm run check
```

To prepare a real plan and run one shard locally (requires network, native toolchain, and suitable dependencies):

```bash
python -m stanbench.plan --profile smoke
# Choose a job_id in work/plan.json that matches your current OS.
python -m stanbench.supervisor --plan work/plan.json --job ubuntu-24.04-cmdstan-000 --work work/shard --output results/shard
python -m stanbench.aggregate --plan work/plan.json --artifacts results --output docs/data
npm install --ignore-scripts --no-audit --no-fund
npm run vendor
python -m http.server 8000 --directory docs
```

Open <http://localhost:8000/>. The aggregation will show the other expected jobs as missing unless you provide their artifacts. Use separate clean environments/workdirs for other engines. On Windows activate the MSVC x64 developer environment before running a local shard. Set the desired profile and license variable for portable mode. Local docs initially contain empty placeholder data, never invented timings or accuracy results.

## Validation and known limitations

See [VALIDATION.md](VALIDATION.md). The infrastructure and statistics have local synthetic tests; the real fork builds and complete GitHub runner matrix are not yet executed. First run smoke, inspect setup logs, and fix any native API/build incompatibilities before requesting the full matrix. Source interfaces may change independently on their development branches. Models using unsupported Stan syntax/includes are recorded as failures; no semantic model rewrites are performed. The full catalog is discovered at run time, so new models may exceed the analysis/shard budget or GitHub Pages size. The website source has syntax checks but has not been browser-rendered with live native results in this environment.

## References

- [PosteriorDB](https://github.com/stan-dev/posteriordb) -- reference model/data cases and posterior draws.
- [ArviZ](https://python.arviz.org/) -- chain-aware Bayesian inference diagnostics and Monte Carlo error.
- [Stan documentation](https://mc-stan.org/docs/) -- sampling and diagnostic semantics.
- [D3.js](https://d3js.org/) -- static site visualizations.

Benchmark code is BSD-3-Clause; upstream Stan, PosteriorDB and npm packages retain their own licenses. The archive does not redistribute PosteriorDB draws, upstream Stan binaries, or portable Microsoft SDK files.
