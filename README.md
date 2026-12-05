# Stan Posterior Benchmark

Cross-platform paired performance and posterior accuracy comparisons for CmdStan,
PyStan 3/httpstan and the rewritten PyStan 2, using PosteriorDB and ArviZ.

**[Results and interactive plots](https://ahartikainen.github.io/stan-posterior-benchmark/)**

## Sources

The planner resolves every branch to an immutable commit before starting work.
CmdStan uses `cmdstan_stanc_tag` (currently `nightly`) because this development
branch requires newer compiler-generated methods than the numbered 2.40.0
release provides. The planner locks the actual x64 Linux, Windows and universal
macOS compiler binaries in the same immutable plan artifact, records their
release/asset IDs and SHA-256 digests, and checks that the release did not
change during download. Each runner verifies and uses its local locked binary;
a retry uses the original bytes, not whatever nightly is available later.
The native Bernoulli and adapter preflight still determine compatibility.

| Component | Repository | Branch |
|---|---|---|
| PyStan 2 | [ahartikainen/pystan2](https://github.com/ahartikainen/pystan2/tree/restructure) | `restructure` |
| httpstan | [ahartikainen/httpstan](https://github.com/ahartikainen/httpstan/tree/support/windows) | `support/windows` |
| PyStan 3 | [stan-dev/pystan](https://github.com/stan-dev/pystan) | `main` |
| CmdStan | [ahartikainen/cmdstan](https://github.com/ahartikainen/cmdstan/tree/feature/windows-portable-toolchain) | `feature/windows-portable-toolchain` |
| PosteriorDB | [stan-dev/posteriordb](https://github.com/stan-dev/posteriordb) | `master` |

## Run the benchmark

Open [Actions / PosteriorDB benchmark](https://github.com/ahartikainen/stan-posterior-benchmark/actions/workflows/benchmark.yml), choose **Run workflow**, and select `main`.

| Input | Default / recommended |
|---|---|
| `profile` | `smoke` first; `full` for the fixed 50 cases |
| `repeats` | 3 (1 for initial smoke) |
| `shard_size` | 10 distinct cases per shard; 50 for one runner per OS |
| `case_filter` | Empty, or a glob restricted to the fixed 50-case suite |
| `windows_profile` | `official` (installed clang-cl/SDK) |
| `publish` | `false` for testing; `true` to deploy GitHub Pages |

For example, with GitHub CLI:

```sh
gh workflow run benchmark.yml -f profile=smoke -f repeats=1 -f publish=false
gh workflow run benchmark.yml -f profile=full -f repeats=3 -f shard_size=10 -f publish=true
```

Enable **Settings / Pages / Source / GitHub Actions** before publishing.
The smoke profile uses two eight-schools cases. Both `standard` and `full`
now use the same fixed reference50 suite (1,000 warmup and 1,000 retained draws
per chain). See `reference50.json` for the exact cases, selection rationale and
historical scalar-output counts. This is a practical diverse suite, not a measured
popularity ranking. Reference archives are validated against the locked revision
at plan time; a missing, invalid or oversized reference stops the plan.

## Experiment design

- Ubuntu 24.04, Windows Server 2022 (Visual Studio 2022) and Intel macOS; Python 3.12.
  The current Python-interface forks discover VS 2022 only. Do not select the
  VS 2026 image until both forks support it.
- Five shards per OS by default: 15 benchmark jobs, not 234. All repetitions of
  a case stay together. The planner balances estimated cost; 10 is a target
  rather than a hard limit on cases per shard.
- All three interfaces execute **sequentially on the same runner**, with separate
  venvs, native dependencies and model caches. They use the installed compiler
  toolchain (GCC, Apple Clang, or clang-cl). Optimization flags and underlying
  Stan versions may differ and are recorded. PyStan 2 explicitly uses optimization
  level 2, following its source CI.
- Four chains, four parallel chains where supported, one thread per chain,
  two build jobs, adapt delta 0.9 and maximum tree depth 10 by default.
- Model and replicate settings are identical across engines. Seeds are matched
  within each repeat; identical seeds do not imply identical trajectories.
- Rotate the starting engine deterministically across cases and cycle through the
  three positions across three repetitions. Never run two engines concurrently.
- First construction is cold at the model level, after native toolchain setup.
  Later repeats are cache-eligible, using the retained model cache or native
  executable; they are not guaranteed cache hits. Fresh Python processes keep
  imports isolated. Five extra fresh-import measurements are stored per backend.
- Timing includes sampling wall time (including warmup), extraction, analysis,
  cold build and cache-eligible build as separate phases. CmdStan has no Python
  import. Its process launch and CSV writes are part of sampling. Native timing
  boundaries are not identical between interfaces.

## Mandatory preflight

Before expanding to the benchmark matrix, the planner validates model/data/reference
hashes and loads every required reference archive. Git checkout disables CRLF
conversion; binary hashes remain strict. Actual reference archives live under
`posterior_database/reference_posteriors/draws/draws/`.

One preflight job per OS uses the same locked commits and backend setup as the
benchmark: httpstan's Windows CI helper, PyStan 2's native installation, and
CmdStan's native Bernoulli example. It then executes two analytic cases (normal
with vector, matrix and generated quantities; beta-binomial) and two real
PosteriorDB cases through the actual adapters, verifying sampling, scalar reference
coverage and accuracy. Analytic cases must pass; real cases may have legitimate
statistical warnings but may not have accuracy mismatches or missing reference
parameters. All three OS jobs must pass before any performance shard starts.
Preflight failures retain diagnostics and do not replace the published dashboard.

## Results and comparisons

For each posterior case, repeat and OS, a ratio is computed only when the baseline
and comparison belong to the same job, runner session, execution attempt and seed.
The model-level speedup is the median of these paired ratios; the cross-model
summary is their geometric mean. Both all completed sampling pairs and pairs
where both engines pass all validation checks are reported. Cold and cache-eligible
build/pipeline phases remain separate. A ratio above 1 is faster than CmdStan.

ArviZ computes rank-normalized R-hat, bulk/tail ESS, MCSE and energy diagnostics.
Reference comparisons retain original chain boundaries, use Holm-adjusted mean/SD
tests with practical thresholds, and flag missing parameters. These are marginal
screening checks rather than proof of joint posterior equivalence. CPU hardware
can vary across shards and OSes; do not treat cross-OS raw times as controlled OS
comparisons. Different Stan versions can also confound interface comparisons.

## Outputs

`docs/data/` is generated by aggregation. It contains:

- `results.csv`, `model_summary.csv`, `parameters.csv`, per-case JSON/CSV,
  `peer_comparisons.csv`, `excluded.csv`, `jobs.csv`, `summary.md`;
- `paired_speedups.csv`, `paired_summary.csv`, and compact `overview.json`;
- `metadata.json`, `plan.json`, `artifact-selection.json`, `runners.json`,
  `environments.json` with runner session, CPU, RAM, disk, OS, compiler, Python,
  package versions, commits, import samples and setup metadata.

Raw numeric posterior and sampler-diagnostic arrays (`draws.npz`, names and
metadata JSON) are retained separately in `draws-*` Actions artifacts for 30 days,
with a 32 MiB uncompressed array budget per execution. They are never published to
Pages. Shard logs and summaries have a requested 90-day retention.

## CI and retries

Permanent workflows: `ci.yml` (fast infrastructure tests), `preflight.yml`
(reusable native gate), `benchmark.yml` (locked plan and paired shards), and
`aggregate-benchmark.yml` (reusable or manual aggregation without sampling).

Use GitHub's **Re-run failed jobs** for native setup failures or incomplete shards.
Artifacts use the immutable original plan; retries replace entire paired shards
so results from different machines cannot be merged into a timing pair. Individual
model failures remain data. The serial paginated artifact downloader retries
transient failures, verifies available checksums and explicitly reports missing
shards. Use **Aggregate benchmark (no sampling)** to regenerate a dashboard from
existing artifacts; enter the workflow run ID, not an individual job ID. Old runs
use their original workflow/analysis commits.

## Local checks

```sh
python -m pip install -r requirements-ci.txt
python -m pytest -q
npm run check
```

These infrastructure checks use synthetic data and mocked adapters; the native
preflight on GitHub Actions is essential before trusting actual results. Do not
start multiple full workflows until preflight has succeeded at least once.

## License

See the repository's `LICENSE` file.
