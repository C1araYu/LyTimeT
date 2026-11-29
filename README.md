# LyTimeT: Towards Robust and Interpretable State-Variable Discovery

Code for the method described by Kuai Yu, Crystal Su, Xiang Liu, Judah Goldfeder,
Mingyuan Shao, and Hod Lipson in [arXiv:2510.19716](https://arxiv.org/abs/2510.19716).
The current video workflow is implemented in [`lytime_paper`](lytime_paper/README.md)
and is available through the existing `main.py`, `eval.py`, and `test.py` commands.

The deterministic video implementation is newly written against the paper's
mechanisms. It is not a recovered submission-time source snapshot, and no claim
is made that its current checkpoints or settings generated the published figures.
Older variational video checkpoints cannot be loaded into this architecture.
The existing CNN/TIDE training and evaluation paths remain available under their
original model names.

## Method

- `vit-tide`: spatial/temporal attention operates on patch tokens before pooling
  to deterministic frame states. A residual MLP with LayerNorm and GELU advances
  states recursively; reconstruction and K-step image prediction train together.
- Supervised probing: training data fit affine probes and normalization;
  validation scores rank latent coordinates. `selected_dim` is an explicit
  state-dimension prior. Test data never select coordinates or fit probes.
- `vit-tide-2`: the selected configuration freezes the encoder
  (`phase2_encoder: frozen`); joint finetuning is an explicit alternative. Selected coordinates and their initial training normalization remain
  fixed, and the decoder/transition are refined with reconstruction,
  K-step prediction, and a Lyapunov energy-increase penalty. Inactive coordinates
  are fixed to training means at every transition.
- Paired nuisance validation compares aligned clean/perturbed state trajectories
  on held-out videos and exports overlays. Background replacement requires
  explicit foreground masks. This measures nuisance sensitivity; it does not
  prove disentanglement or establish unique physical coordinates.

The implementation uses fixed `W=I` in standardized coordinates for the Lyapunov
penalty. The selected ranking rule, context length, augmentation strengths, loss weights,
and architecture are documented in the
[technical guide](lytime_paper/README.md). The penalty is not a guarantee that a
physical system contracts globally.

## Environment and data

The deterministic runner uses PyTorch, NumPy, Pillow, PyYAML, scikit-learn, and
Matplotlib. Its synthetic tests were run with the workspace's PyTorch 2.7
installation. `environment.yml` retains the older CNN/symbolic-regression
experiment environment; it is not a lockfile for this new runner. Julia/PySR
is only needed for the separate original symbolic-regression workflows.

Store frames as `DATA_ROOT/DATASET/TRAJECTORY_ID/FRAME_ID.png`. The configuration's
`data_filepath` points to `DATA_ROOT`. Split JSON files must contain disjoint
`train`, `val`, and `test` trajectory lists and reside at
`DATASET/datainfo/data_split_dict_SEED.json` (repository `datainfo/DATASET` is a
fallback). Individual RGB frames are used; images are not paired side by side.

Probing needs physical variables aligned exactly to frame IDs, conventionally
`DATASET/states.npy` with shape `[trajectory, frame, variable]`. Set `target_fields`
explicitly when choosing numeric columns or named dictionary fields. Labels are
optional for phase-one training and nuisance validation; supervised selection
requires training and validation labels.

Optional `foreground_mask_dir` points to masks arranged as
`MASK_ROOT/TRAJECTORY_ID/FRAME_ID.png`. Relative mask paths are resolved within
the dataset directory. White pixels mark foreground to preserve, black pixels
mark replaceable background. Masks are resized with nearest-neighbor sampling.
They must cover every used frame; no foreground segmentation is inferred.

## Training, probing, and evaluation

Run these commands from the repository root. Spring-mass examples exist for
seeds 1, 3, and 4; replace the filename to select another seed.

```bash
python main.py configs/spring_mass/vit/config1.yaml --mode check
python main.py configs/spring_mass/vit/config1.yaml --mode train
python main.py configs/spring_mass/vit/config1.yaml --mode probe
python main.py configs/spring_mass/vit_phase2/config1.yaml --mode train
python eval.py configs/spring_mass/vit_phase2/config1.yaml
python main.py configs/spring_mass/vit_phase2/config1.yaml --mode validate
```

`eval.py CONFIG --checkpoint FILE.pt` and `test.py CONFIG --checkpoint FILE.pt`
are aliases for the current runner's test mode. Modern flags also support
`--mode check` for data/configuration inspection without model evaluation.
The older four-positional-argument `eval.py` interface accepts new `.pt`
checkpoints or directories containing `best.pt`; old `.ckpt` video weights fail
with migration guidance. Original CNN configs retain their old evaluation path.

`scripts/vit_train.sh DATASET GPU_ID` trains existing `vit/config*.yaml` files
sequentially, including the dataset's actual seed set, and writes timestamped
logs. It runs in the foreground. Set `LYTIMET_PYTHON` to select a Python binary.

Phase two requires `phase1_checkpoint` and `probe_artifact`. Checkpoint, split,
context, seed, selected coordinates, normalization, and target-column provenance
are checked. Use `--resume` after increasing `epochs` to continue a saved run.
Optimizer, scheduler, and RNG state are restored. Fresh runs refuse to overwrite
nonempty output directories; use `--output-dir` for another destination.

The examples use two observed frames, an eight-frame prediction horizon, batch
size eight, stride one, and the full 1000-epoch schedule. A bounded train/validation
screen followed by three-seed confirmation selected a frozen encoder and
`lambda_lyap: 30.0`; these choices passed the common-horizon motion checks.
Long-horizon physical prediction remains poor on some seeds, so this selection
does not establish stability or published-paper accuracy.
These are explicit implementation choices. A benchmark comparison must hold the
observed-frame budget fixed across methods. State exports are aligned to the
last observed frame; the initial `context_frames - 1` frames have no complete
context and are not exported.

The tested compact model has 882,051 parameters and a positional capacity of
16 frames, while each state observes two frames. This differs from the paper's
approximately 102M-parameter model in Table 3 and its reported T=16 setting.
The two-frame context, fixed `W=I`, and chosen state-dimension priors are explicit
implementation choices. No original experimental source code was recovered.

## Outputs and validation

Each run writes versioned `checkpoints/{best,last}.pt`, training history, and
`variables/{train,val,test}/{ids,latent,state}.npy`. Checkpoint selection uses
full-trajectory validation loss, aggregated by sample counts. TwoNN intrinsic dimension is measured separately on train and
test state clouds, without fitting a scaler to test data. TwoNN does not silently
set the requested selected-state dimensionality. Held-out linear-probe AMSE/R²
is reported when a fitted artifact is available. Phase two calibrates a current
affine readout from training active states without reranking or renormalizing;
test reports separate its scores from the initial phase-one probe. The readout
is bound to checkpoint/data hashes and records state-scale and conditioning
diagnostics. Fixed-anchor forecast reports include both readouts, pixel errors,
persistence baselines, and temporal variance. The current runner does not
claim to reproduce the paper's MI tables, Lite speedups, or ablation results.

`--mode validate` writes paired state arrays, trajectory overlays, and normalized
sensitivity metrics under `nuisance_validation/`. Normalization uses training
statistics only. Brightness, texture, and occlusion conditions are evaluated
separately; background replacement is reported unavailable without explicit
foreground masks. The report records perturbation strengths, RNG seeds, evaluated
trajectory IDs, and actual input-pixel changes. No thresholds are used to claim
that a representation has passed a disentanglement test.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

These tests use small synthetic data. Production training and evaluation must be
run separately before making performance or scientific claims.

## Citation and license

```bibtex
@article{yu2025lytimet,
  title={LyTimeT: Towards Robust and Interpretable State-Variable Discovery},
  author={Yu, Kuai and Su, Crystal and Liu, Xiang and Goldfeder, Judah and Shao, Mingyuan and Lipson, Hod},
  journal={arXiv preprint arXiv:2510.19716},
  year={2025}
}
```

Released under the [MIT license](LICENSE).
