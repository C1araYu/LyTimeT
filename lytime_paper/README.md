# Video prediction and state extraction

The existing `main.py` entrypoint runs `vit-tide` and `vit-tide-2` through this
implementation. Other model names keep their existing trainer. These modules
implement the mechanisms described in arXiv:2510.19716; they are newly written
code, not a recovered source snapshot or a claim to reproduce the published
figures. Earlier variational checkpoints are incompatible and are rejected.

Phase one uses spatial and temporal attention while retaining patch tokens,
then pools to a deterministic state. A residual MLP recursively advances that
state. Reconstruction and K-step prediction train together. Phase two selects
coordinates with supervised linear probes, freezes the encoder, and refines
the decoder and transition with reconstruction, prediction, and Lyapunov losses.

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
and frozen encoder state. Configuration, split, seed, phase, context, and model
architecture are checked. Fresh training refuses to overwrite a nonempty run
directory; `--output-dir` selects another destination. `--device cpu` is
available for small checks; the examples request CUDA for training.

Each run saves `checkpoints/{last,best}.pt`, `history.jsonl`, and `run_config.json`.
The best checkpoint is selected only using validation loss. After training,
`variables/{train,val,test}/{ids,latent,state}.npy` contain full encoder states
and active states; `variables/metadata.json` describes the alignment and selected
coordinate order. Train and test TwoNN estimates are computed separately, without
combining splits. Degenerate point clouds produce an explicit undefined result.
`--mode test` additionally writes test losses and, when a probe is present,
held-out linear-probe AMSE/R². Reconstruction loss alone is not a long-horizon
forecast score; the reported `pred_loss` evaluates the configured K-step horizon.

## Explicit implementation choices

The paper does not supply every architecture or training detail. The example
configuration uses C=16, K=4, a 64-dimensional latent, six attention blocks,
eight heads, 16-pixel patches, and AdamW with zero weight decay. The benchmark
adapter may choose a different C for a shared observed-frame budget. These
choices must be held fixed and reported in comparisons. All are configurable;
they are not evidence of the original experiment settings.

Coordinate ranking uses the maximum positive validation R² of per-coordinate,
per-target affine probes; ties follow coordinate index. A fitted artifact records
the full ranking separately in `ranked_indices`. Selected-coordinate artifacts
and model active-state exports both use ascending coordinate index. Inactive full-state coordinates
are fixed to training means after every transition. Phase-two active coordinates
are standardized using training statistics.

The Lyapunov term uses fixed `W=I` in this standardized coordinate system,
penalizing increases of squared state norm. The example weight is 0.1. This
choice avoids a freely trainable W collapsing to zero; it is a soft penalty, not
a guarantee of global contraction or a claim that every physical system is
contractive. TwoNN uses the direct maximum-likelihood distance-ratio estimator;
it does not set `selected_dim` automatically.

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
methods; this differs from the standalone sixteen-frame examples above.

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
These commands have not been run on production data as part of implementation.

Synthetic validation (no production training):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_paper*.py' -v
```
