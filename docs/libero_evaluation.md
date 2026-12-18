# LIBERO-Pro and LIBERO-Plus evaluations

`python -m roboarchitect libero-transfer` evaluates any declared set of policy/harness pairs. It runs **every method on Pro before starting any method on Plus**, then writes validated JSON and CSV success-rate tables. There is no training, policy selection, or scheduler submission in this command.

The supplied profiles are:

| Benchmark | Coverage per method | Episodes |
|---|---|---:|
| Pro | Spatial, Object, Goal, Long; ten tasks per suite; Object, Semantic (`lan`), Swap, Task; saved states 0–4 | 800 |
| Plus | All 40 base tasks and seven perturbation categories; 175 variants per suite, 100 per category | 700 |

Both use environment/policy seed 7, 20 Hz control, 10 settling actions, and policy-action limits 220 / 280 / 300 / 520 for Spatial / Object / Goal / Long. Success is the native task predicate, latched after each action; stop at first success. The 700-case Plus manifest is our frozen stratified sample, not a published full-dataset score. Its variant names resolve through the native benchmark registry; classification indices are not treated as native task indices.

## Configure once

Copy [the example](../experiments/libero_transfer.example.json) and edit its four methods: π0.5, the frozen evolved harness on π0.5, FastWAM, and SANA-Robot-AR. A method specifies `pro_setup`, `plus_setup`, and `harness`. Use the passthrough harness for policies evaluated without an evolved harness. Replace the evolved-harness placeholder with the exact frozen file; do not evolve or select it on evaluation outcomes.

Each setup must point to an existing **local pinned checkpoint**. Copy a setup before editing if other experiments use it. Paths inside the chain config resolve relative to the repository root; absolute paths are accepted. Paths to interpreters/repositories go in a separate paths JSON, as in the existing `evaluate` command.

- π0.5: use the pinned local snapshot of `lerobot/pi05_libero_finetuned` in both setups.
- FastWAM: use the directory containing `libero_uncond_2cam224.pt` and its matching dataset statistics. Set `python.fastwam`, `repositories.rlinf`, and `DIFFSYNTH_MODEL_BASE_PATH` to the cached Wan components. The adapter uses the existing tested native recipe: 32-action chunks, 10 executed actions, 10 denoising steps, shift 5.
- SANA: set `python.sana_robot_ar` and `repositories.sana`. Its setups point to deployment JSON files; edit their policy, VAE, Gemma, metadata and normalization paths. The adapter calls the native episode policy and controller conversions. Use [NVlabs/Sana at d92b529](https://github.com/NVlabs/Sana/tree/d92b52903598acc5e03d1ab0d7c7d1d46609b955) and its inference dependencies in a separate environment. Pro uses 10 denoising steps, video guidance 3 and 8 executed actions; Plus uses 2 steps, guidance 1 (disabled) and 16 actions. Both use the native eager BF16 path, 32-action chunks and stride-4 video observations. Joint state and controller-frame calibration are provided explicitly; absolute commands are never clipped as normalized delta commands.

The target environment has a filled-in config at `.runtime/libero_transfer/config.json` and paths at `.runtime/libero_transfer/paths.json`. Those files contain machine-specific checkpoint paths and stay outside Git. Its SANA runtime uses Python 3.12, PyTorch 2.9.1 CUDA 13, and the upstream ARM64 FlashAttention wheel for that ABI. Native imports and CPU state conversion have been checked; GPU inference still requires the preflight below.

## Prepare, validate, and run later

For the prepared environment:

```bash
export HF_HOME=/spatial-storage/ishaan/hf_cache
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/.runtime/fastwam-components"

/spatial-storage/ishaan/micromamba/envs/harness/bin/python -m roboarchitect libero-transfer \
  --config .runtime/libero_transfer/config.json \
  --paths .runtime/libero_transfer/paths.json \
  --out /a2h-storage/a2h-runs/eval/ishaan/roboarchitect/compact_four_policy_ready_minimal \
  --stage prepare
```

`prepare` validates the manifests and freezes setups, harnesses, checkpoint-file identities, relevant code hashes, seeds, limits and per-block episode lists. It starts no model, simulator, GPU job or scheduler job. The four-method configuration has **6,000 scored episodes**. New output directories are required when frozen inputs change. Small checkpoint/config files are hashed; large files are guarded by their resolved paths, sizes and modification times, relying on their previously verified checkpoint downloads.

Inside an allocated GPU job, run the same command with `--stage preflight`. It exercises short native policy episodes in both benchmarks for every method and checks simulator reset/observations. These are readiness checks, not benchmark scores. A preflight failure blocks scoring; an unsupported kernel or coordinate/runtime problem must be fixed before proceeding.

Run with `--stage all` to execute preflight → all Pro methods → all Plus methods → report. It resumes completed blocks. Alternatively, a scheduler can invoke these stages in order, using the same config, paths and output directory:

```text
preflight
pro:pi05
pro:evolved_harness
pro:fastwam
pro:sana_robot_ar
plus:pi05
plus:evolved_harness
plus:fastwam
plus:sana_robot_ar
report
```

Use `afterok` dependencies between scheduler jobs. The code independently reloads and validates **all Pro outcomes** before allowing a Plus stage; a scheduler exit status alone is insufficient. Nothing submits these jobs automatically. `--stage report` only reads cached outcomes and regenerates reports; it starts no simulator or policy. Select the visible GPU with `--gpu` (default 0).

## Memory, recovery, and reporting

Run one episode at a time. Each suite/perturbation block has independent harness memory; Plus uses suite/category blocks. Native `EpisodeList` determines a fixed sorted order within each block for every method. Metadata and population weights follow episode identities through that ordering. SANA also rejects concurrent episodes because its native video stream is shared within the policy server.

Completed, valid blocks are reused, including ordinary task failures. An interrupted or errored block is archived with an `.interrupted-...` suffix and rerun from its beginning with fresh memory. This avoids mixing partial/later memory with retried earlier episodes. Incomplete blocks may therefore cost additional rollouts on resume. A filesystem lock prevents two chains writing the same output directory concurrently.

Pro reports balanced task-condition mean success, equal to pooled success for this balanced profile. Plus reports `sum(population_weight * success) / sum(population_weight)`, estimating success over the 10,030-variant population; also report the unweighted sample rate and equal-task macro rate. The manifest's population and sample counts are checked per task/category stratum. Results include suite/perturbation breakdowns. Missing, duplicate, wrong-seed, wrong-horizon, errored or inconsistent native results prevent a complete table. Cached reports must match their native episode manifests and their method, harness and frozen-input provenance. Reports are `comparison.json`, `comparison.csv`, and `reports/{pro,plus}/METHOD.json`; status is in `status.json`.

Change the Pro profile to choose other supported suite/perturbation/state combinations and horizons. Replace the Plus manifest to use other declared variants, retaining valid task/category sample counts and weights. Every method in a run always receives the same declared cases. Published numbers from different protocols belong in a separately labelled reference table.
