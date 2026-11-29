# Video prediction and state extraction

The existing `main.py` entrypoint runs `vit-tide` and `vit-tide-2` through this
implementation. Other model names keep their existing trainer. These modules
implement the mechanisms described in arXiv:2510.19716; they are newly written
code, not a recovered source snapshot or a claim to reproduce the published
figures. Earlier variational checkpoints are incompatible and are rejected.

Phase one uses spatial and temporal attention while retaining patch tokens,
then pools to a deterministic state. A residual MLP recursively advances that
state. Reconstruction and K-step prediction train together. Phase two selects
coordinates with supervised linear probes and refines the decoder and transition
with reconstruction, prediction, and Lyapunov losses. `phase2_encoder: frozen`
keeps the encoder fixed; `finetune` jointly updates it. Both modes keep the
selected indices and initial training mean/scale fixed throughout refinement.

## Fixed configuration for the current campaign

The architecture and training configuration are selected and fixed for this
campaign; no implementation choice is awaiting a tuning decision. Both repositories
use patch-token temporal/spatial attention (six blocks, eight heads, width 64,
16-pixel patches), a 64-dimensional deterministic latent, a residual transition,
and a deconvolution decoder with fixed-last-observed forecast skips. Observed
context is C=2 and recursive prediction horizon is K=8. The model has 882,051
parameters with max_frames=16 positional capacity.

Phase two uses greedy-forward supervised coordinate selection, a frozen encoder,
fixed training normalization, W=I, and Lyapunov weight 30. Learning rates are
0.001/0.0003 for phases one/two; batch size is eight and both phases run 1000
epochs. Dataset-specific retained dimensions remain explicit physical-state
priors. Entry-point defaults now use greedy-forward ranking and phase-two weight
30; the benchmark wrapper also defaults to K=8. Explicit alternative settings
remain available for controlled comparisons.

The decision uses the completed spring-mass three-seed screen reported below:
weight 30 passed the motion and encoded-information checks for all three seeds;
weight 100 failed the motion floor on seed 4, and tested encoder-finetuning
variants degraded physical information. This fixes the current configuration,
not a claim of optimality on every dataset or recovery of the publication's
original settings. Long-horizon physical errors and the documented differences
from the paper remain limitations. The running campaign already specifies these
values explicitly and continues on its immutable source snapshot.

## Data and time alignment

`data_filepath` contains `dataset/trajectory_id/frame_id.png` and the split JSON
at `dataset/datainfo/data_split_dict_SEED.json`. Repository `datainfo/dataset`
is a fallback. Train, validation, and test trajectory IDs must be disjoint.
Each item is a chronological clip `[T,3,H,W]` of individual images with matching
`[trajectory_id,frame_id]` identifiers. No image pairs or label shifts are used.
Missing trajectories, frame gaps, duplicate IDs, and clips shorter than required
raise an error.

`context_frames=C` fixes the number of observed frames for each encoded state.
Training clips contain at least `C + prediction_horizon` frames. A state from
frames `t-C+1,...,t` is aligned to the physical label at frame `t`; prediction
step one targets `t+1`. Exports use full trajectories and produce IDs from
frame `C-1` onward. A fixed context is also used during inference.

Probing requires `states.npy` with shape `[trajectory,frame,variable]`, or an
explicit `target_file`. Numeric arrays can use integer `target_fields`;
dictionary `.npy` targets require named `target_fields`. Position and velocity
are separate physical variables. The spring-mass examples explicitly select
columns `[0,1]` and set a two-dimensional state prior. `selected_dim` is an
explicit prior, not an automatically discovered result.

Probes fit on training trajectories and rank coordinates using validation
scores. Centering and scaling also use training data only. Test label rows are
consumed only when generating the held-out probe report. A shared target array
may store all splits, but only the selected split's rows are used. Test data are never
inputs to the ranking function. Saved artifacts include split IDs, the source
checkpoint digest, context length, and split-file digest.

## Commands

Run from this repository. Relative data, log, checkpoint, and output paths in
configuration are resolved from the repository root; the config argument itself
is resolved from the current directory. `check` validates data/configuration
without running training or model evaluation.

```bash
python main.py configs/spring_mass/vit/config1.yaml --mode check
python main.py configs/spring_mass/vit/config1.yaml --mode train
python main.py configs/spring_mass/vit/config1.yaml --mode probe
python main.py configs/spring_mass/vit_phase2/config1.yaml --mode train
python main.py configs/spring_mass/vit_phase2/config1.yaml --mode test
python main.py configs/spring_mass/vit_phase2/config1.yaml --mode validate
```

Configs for seeds 3 and 4 use the same entrypoints. The historical trailing `NA`
argument is accepted for phase one. Phase two requires a specific phase-one
checkpoint and its fitted probe artifact, configured as `phase1_checkpoint`
and `probe_artifact` or supplied through flags. Shape-compatible weights with
different metadata are not silently accepted.

Use `--resume` to continue the run's last checkpoint after increasing `epochs`,
or `--resume /absolute/path/last.pt` to specify it. Exact epoch-boundary resume
restores optimizer, scheduler, Python/NumPy/Torch RNG state, selected coordinates,
and the encoder mode. Configuration, split, seed, phase, context, and model
architecture are checked. Fresh training refuses to overwrite a nonempty run
directory; `--output-dir` selects another destination. `--device cpu` is
available for small checks; the examples request CUDA for training.

Each run saves `checkpoints/{last,best}.pt`, `history.jsonl`, and `run_config.json`.
Training runs the configured full 1000 epochs, with no update cap or early stop.
The best checkpoint is selected only using validation loss. Validation and test
losses use full trajectories, batch size one, and aggregate reconstruction by
observed-state count and prediction/Lyapunov terms by forecast sample count.
After training,
`variables/{train,val,test}/{ids,latent,state}.npy` contain full encoder states
and active states; `variables/metadata.json` describes the alignment and selected
coordinate order. Train and test TwoNN estimates are computed separately, without
combining splits. Degenerate point clouds produce an explicit undefined result.
`--mode test` additionally writes test losses and, when a probe is present,
held-out linear-probe AMSE/R². Reconstruction loss alone is not a long-horizon
forecast score; the reported `pred_loss` evaluates the configured K-step horizon.

Both phase-two encoder modes fit an affine physical readout with an intercept
from the current best checkpoint's clean training active states. Validation
only scores this map; coordinates are never reranked and active states are not
normalized again. `current_readout.json` and `readouts/CHECKPOINT_SHA.json` bind
the calibration to the exact current and initial checkpoint, initial probe,
target contents, split, selected coordinates, and original normalization.
Artifacts include train/validation row-ID hashes and trajectory IDs. Test mode
reuses this artifact; if missing, it first creates one from train/validation only.
Test labels are never passed to the fit function.

Exports include `physical_readout.npy`. Held-out metrics distinguish
`current_readout` from `initial_probe`, whose coefficients can become stale when
the encoder is finetuned. `validation_forecasts.json` and `test_forecasts.json`
score 16-frame forecasts at offsets 0,20,40 where available, and a first-anchor
rollout up to 58 frames. They report pixel and physical errors, persistence,
temporal variance, and both physical readouts. These reports do not select a
checkpoint. Calibration also records initial/current state means, standard
deviations, covariance eigenvalues, energy, coefficient norms, and design
condition numbers. Joint finetuning can contract latent scale and compensate
in the decoder/readout; good pixel error or calibrated R² alone does not rule
that out.

## Documented implementation choices

The paper does not supply every architecture or training detail. The example
configuration uses C=2, K=8, a 64-dimensional latent, six attention blocks,
eight heads, 16-pixel patches, batch size eight, stride one, gradient clipping
at norm one, and AdamW with zero weight decay. Phase-one learning rate is .001
with decay epochs 20,50,100,300,600; phase two uses .0003 and 20,50,100,300.
Both train for 1000 epochs. The benchmark shares the two-frame observation budget. These
choices must be held fixed and reported in comparisons. `max_frames=16` retains
the positional capacity of the tested architecture; it does not expand the
observed context beyond C=2. This compact model has 882,051 parameters, versus
approximately 102M reported in the paper's Table 3. Its two-frame context also
differs from the reported T=16 setting. All are configurable; they are not
evidence of the original experiment settings or a reproduction of that model.

`ranking_method: max_positive` uses the maximum positive validation R² of
per-coordinate, per-target affine probes. `greedy_forward`, used by the examples,
adds coordinates by multivariate mean validation R² with all coefficients fitted
on training rows. Ties follow coordinate index. A fitted artifact records
the full ranking separately in `ranked_indices`. Selected-coordinate artifacts
and model active-state exports both use ascending coordinate index. Inactive full-state coordinates
are fixed to training means after every transition. Phase-two active coordinates
are standardized using training statistics.

The Lyapunov term uses fixed `W=I` in this standardized coordinate system,
penalizing increases of squared state norm. The bounded comparison selected
`phase2_encoder: frozen` and `lambda_lyap: 30.0`. These are engineering choices
supported by the measured screening budget, not recovered publication settings. This
choice avoids a freely trainable W collapsing to zero; it is a soft penalty, not
a guarantee of global contraction or a claim that every physical system is
contractive. TwoNN uses the direct maximum-likelihood distance-ratio estimator;
it does not set `selected_dim` automatically. `forecast_skip_policy` accepts
`fixed_last_observed` (the example default) or `none`; reconstruction retains
its encoder patch skips in either case.

The separate bounded selection harness uses common 16-frame pixel MSE to choose
pilot checkpoints; production uses the weighted reconstruction/prediction/
Lyapunov validation objective. Production examples use the original per-seed
splits. The pilot excluded the union of test trajectories across compared seeds.
These validation and split differences must be recorded when comparing results.

## Bounded selection and its limits

The spring-mass screen used 6000 phase-one updates followed by 2400 phase-two
updates, batch size eight, and seeds 1,3,4. All tuning excluded the union of the
three official test splits. The chosen phase-two rule is greedy forward selection,
two active coordinates, a frozen encoder, and Lyapunov weight 30. The pixel-best
checkpoint was step 2400 for each of these three runs.

| Seed | Pixel MSE, 16 frames | Motion variance ratio, 16 frames | Encoded R², position / velocity | Pixel MSE, 58 frames | Physical MSE / training variance, position / velocity, 58 frames |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.00931118 | 0.09233 | 0.89907 / 0.97636 | 0.01401303 | 3.28583 / 0.76930 |
| 3 | 0.01102534 | 0.31215 | 0.46303 / 0.98772 | 0.02125105 | 317.06834 / 11.66480 |
| 4 | 0.01066650 | 0.19523 | 0.22913 / 0.95978 | 0.01276045 | 11.98869 / 21.90632 |

All three clear the declared common-horizon motion floor of 0.05 and beat pixel
persistence at that horizon. The unweighted mean 16-frame pixel MSE is
0.01033434 (mean ratio to persistence 0.67609). The selected coordinates have
positive encoded R² for both variables, but position information varies greatly
by seed. Mean 58-frame pixel MSE is 0.01600818, and seed 3 is worse than pixel
persistence at this horizon. Physical forecasts remain inaccurate, especially
on seeds 3 and 4; finite errors and preserved motion do not establish stability.

Weight 100 had slightly lower mean 16-frame pixel error, but its pixel-best
seed-4 checkpoint had a motion ratio of only 0.000644, failing the unchanged
motion floor. Lower weights could improve short-horizon pixels while allowing
large physical-state drift. The tested joint-finetuning variants degraded
encoded physical information despite recalibrating their readouts. These
observations justify the chosen admissible finalist within this budget, not a
global optimum. The full 1000-epoch campaign must measure actual performance;
longer training is not a guarantee that these shortcomings disappear. Fixed
`W=I`, the two-dimensional prior, the compact architecture, and C=2 remain
implementation assumptions, and no original experimental code was recovered.

Clip-consistent brightness, texture, and occlusion augmentation is configured
explicitly. Background replacement requires `foreground_mask_dir` containing
`TRAJECTORY_ID/FRAME_ID.png` masks, where white preserves foreground and black
permits replacement. Relative mask directories are resolved within the dataset
directory, and masks are resized with nearest-neighbor interpolation. Missing
masks fail instead of guessing segmentation. Augmented clips provide
both observed and target frames during training; validation and testing are
unaugmented. No implicit foreground segmentation is performed.

## Paired nuisance validation

`--mode validate` is separate from ordinary unaugmented test scoring. It compares
the same held-out frame IDs before and after clip-consistent brightness, texture,
occlusion, and masked background perturbations. It writes original/perturbed
state arrays, input-pixel change measures, standardized state deviations, paired
trajectory correlations, and overlay plots under `nuisance_validation/`.
Background replacement is explicitly unavailable when masks are absent.

Normalization uses phase-two training statistics from the checkpoint, or fresh
training-only encoder statistics for phase one. Neither test labels nor test
normalization fits are used. Reports include every evaluated trajectory ID,
random seed, augmentation parameters, selected-coordinate order, and checkpoint
digest. Defaults are engineering choices, not settings recovered from the paper.
The optional `nuisance_validation` configuration accepts `seed`,
`max_trajectories`, `plot_trajectories`, and a `conditions` mapping from a safe
condition name to `ClipAugmentations` parameters. Identity/no-op conditions are
useful controls; nonzero input changes are reported so an unchanged image cannot
be mistaken for learned invariance. Trajectory overlap measures sensitivity;
it does not by itself prove disentanglement, identifiability, or physical validity.
Clean trajectory variance and constant-coordinate flags accompany the deviations:
a collapsed state can be invariant while containing no useful dynamics.

The reusable `validation.evaluate_nuisance_invariance` function accepts the
model, a test `FrameClipDataset`, output directory, context length, and optional
full-dimensional training center/scale. It has no runner or checkpoint-loader
dependency, so the benchmark uses the same report implementation.

## Benchmark commands

Run these from `neural-state-variables-v4-eval`, using its writable `configs`
directory. Keep the same fresh output directory throughout the sequence. The
benchmark examples use a two-frame observed context for comparison with other
methods, matching the standalone examples above.

```bash
python representation.py -config configs/spring_mass/trial1/vit_tide.yaml -mode train --output-dir outputs_vit_rerun
python representation.py -config configs/spring_mass/trial1/vit_tide.yaml -mode test_all --output-dir outputs_vit_rerun
python representation.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode probe --output-dir outputs_vit_rerun
python representation.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode train --output-dir outputs_vit_rerun
python representation.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode test_all --output-dir outputs_vit_rerun
python representation.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode validate_variables --output-dir outputs_vit_rerun
python regress.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode train --output-dir outputs_vit_rerun
python regress.py -config configs/spring_mass/trial1/vit_tide_2.yaml -mode test --output-dir outputs_vit_rerun
```

Regression is a separately fitted downstream dynamics evaluation. It does not
replace the model's own residual transition or its native forecast evaluation.
The full production queue is launched; at configuration finalization, six Phase 1
runs are active. Phase 2, regression, and final summaries remain pending.

Synthetic validation (no production training):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_paper*.py' -v
```
