# LyTimeT video model and experiments

This implementation follows the mechanisms in [LyTimeT](https://arxiv.org/abs/2510.19716).
It is a reconstruction of the method, not recovered submission-time source.
The full-model implementation is available; reproduction of the published
experimental results is still in progress. Configurations specify experiment
baselines, not confirmed per-dataset optima.

## Model

Temporal and spatial attention operate on patch tokens before pooling into
frame states. A residual MLP advances the latent state recursively. Phase 1
jointly minimizes image reconstruction and multistep prediction losses. Phase 2
uses supervised linear probes fitted on training trajectories and scored on
validation trajectories to rank and retain coordinates. It keeps reconstruction
and prediction training and adds the quadratic Lyapunov increase penalty.
Full-model configs jointly finetune the encoder, decoder and transition.
TwoNN estimates intrinsic dimension; Levina–Bickel is not used in this workflow.

| Setting | Full-model configuration |
| --- | --- |
| Images / patches | 128×128 RGB / 16×16 |
| Observed frames / prediction horizon | 16 / 8 |
| Attention blocks / width / heads | 6 / 1024 / 16 |
| Feedforward expansion | 4 |
| Full latent dimension | 64 |
| Decoder channels | 64 |
| Residual transition hidden width / depth | 128 / 2 |
| Lyapunov matrix | Learned, initialized to identity |
| Total parameters | 102,209,667 |
| Precision / effective batch | FP32 / 8 (microbatch 2, accumulation 4) |
| Final training budget | 1,000 epochs per phase |

Width, depth and heads are an explicit structural reconstruction: matching the
paper's rounded parameter count does not uniquely identify its original layers.
The observation window, horizon, decoder, optimization and augmentation settings
are recorded in each YAML. The active video examples replace the former
882,051-parameter configuration. Model defaults retain compatibility with
explicit older configurations.

Reconstruction uses observed patch skip features. Forecasts support
`forecast_skip_policy: fixed_last_observed` and `none`; neither uses future
labels or target features. The paper does not specify forecast skip conditioning.
These policies are compared on validation data because low pixel error can
coexist with nearly constant latent states. Selected dimensions and initial
training normalization remain fixed during Phase 2. Learned W and state scales
are monitored; low Lyapunov loss alone does not prove informative dynamics.

## Dataset priority

The current experiments prioritize datasets required by the benchmark.

| Dataset | Supervised selected dimension |
| --- | --- |
| single_pendulum, spring_mass, duffing, vanDerPol | 2 |
| lorenz63, roessler | 3 |
| double_pendulum, double_pendulum_sim | 4 |
| elastic_pendulum | 6 |

Configs exist for seeds 1, 2 and 3. Original spring-mass seed 4 configs are archived under
`configs/legacy` for existing experiment compatibility. Dimensions are explicit physical-state priors, not
values chosen from test labels or silently inferred by TwoNN.
`cylindrical_flow` has Phase 1 configs; energy labels cannot replace its missing
complete physical states for supervised Phase 2. Original-paper datasets not
needed by the benchmark are deferred.

## Data and alignment

`data_filepath` contains `DATASET/TRAJECTORY_ID/FRAME_ID.png` and
`DATASET/datainfo/data_split_dict_SEED.json`. Train, validation and test
trajectory lists must be disjoint. Physical labels are stored in `states.npy`
with shape `[trajectory, frame, variable]`; `target_fields` selects columns.
Missing frames, duplicate IDs and short clips raise errors.

A state observing frames `t-C+1,...,t` is aligned with the label at `t`.
One transition predicts `t+1`; no paired-frame or half-step offset is used.
Exports begin at frame `C-1`. Background replacement needs foreground masks
and is disabled when those masks are unavailable.

## Train and evaluate

Run from the repository root. Relative data, log and checkpoint paths in YAML
resolve from that root. These commands use the same per-seed configuration:

```bash
python main.py configs/single_pendulum/vit/config1.yaml --mode check
python main.py configs/single_pendulum/vit/config1.yaml --mode train
python main.py configs/single_pendulum/vit/config1.yaml --mode probe
python main.py configs/single_pendulum/vit_phase2/config1.yaml --mode train
python main.py configs/single_pendulum/vit/config1.yaml --mode test
python main.py configs/single_pendulum/vit_phase2/config1.yaml --mode test
```

Use test mode after model and hyperparameter selection. Standard training and
short-screen confirmation do not open the held-out test set. Full-epoch YAMLs
have no update cap or early stopping. Separate screening scripts have explicit
smaller budgets; a screening winner still needs full-budget, three-seed
confirmation before being reported as a reproduction.

`accumulate_grad_batches` preserves the effective batch with smaller
microbatches. The final partial group uses its actual sample count.
`activation_checkpointing` recomputes activations without changing parameter
count. `window_batch_size` bounds simultaneous context windows in training and
validation. Checkpoints record these settings.

Phase 2 needs a matching Phase 1 checkpoint and train/validation-fitted probe;
YAMLs specify their expected paths under `logs/full_model`. Explicit alternatives
use `--checkpoint`, `--phase1-checkpoint`, `--probe-artifact` and `--output-dir`.
`--resume` restores optimizer, scheduler and RNG state after checking identities.
Compact checkpoints are incompatible with full-model parameter shapes.

## Metrics and provenance

Runs write `checkpoints/{best,last}.pt`, `history.jsonl` and `run_config.json`.
Only validation selects checkpoints. Explicit test mode writes test losses,
aligned states, physical readout metrics and forecast diagnostics. Reports
include Gaussian-KDE MI, raw-unit physical AMSE and TwoNN; standardized physical
errors are separately named. Metric definitions, state units and preprocessing
must match before comparing paper tables.

Affine physical readouts fit current training states. The solver internally
centers training states and targets to avoid numerical rank loss from large
offsets, then returns coefficients in original coordinates. Validation and test
labels do not influence fitting. Artifacts bind readouts to checkpoint, split
and target hashes and record coordinate, covariance and conditioning diagnostics.

Current short runs show weak physical recovery and state drift on several
datasets. Validation experiments compare forecast skip dependence and learning
rate while holding the full architecture fixed. Published results, Lite
ablations and throughput figures have not been reproduced.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```
