# LyTimeT: Towards Robust and Interpretable State-Variable Discovery

Implementation of the method described by Kuai Yu, Crystal Su, Xiang Liu,
Judah Goldfeder, Mingyuan Shao and Hod Lipson in
[arXiv:2510.19716](https://arxiv.org/abs/2510.19716).

The video implementation uses patch-level factorized temporal/spatial attention,
deterministic latent states, an explicit residual transition and recursive
multistep prediction. Phase 2 retains the Phase 1 objective, selects coordinates
through supervised linear probing and adds Lyapunov regularization. Intrinsic
dimension estimation uses TwoNN.

Active video configs define a 102,209,667-parameter model with 16 observed frames,
width 1024, six attention blocks and 16 heads. Full training uses an effective
batch of eight and 1,000 epochs per phase. Microbatches and activation
checkpointing reduce memory use without shrinking the architecture. These
settings reconstruct the paper's structure and scale; they are not recovered
original source. Published results and final per-dataset parameters have not
yet been reproduced or confirmed.

See the [model and experiment guide](lytime_paper/README.md) for exact settings,
alignment, metrics and checkpoint compatibility. Earlier CNN and symbolic
regression paths retain their original model names. The video method has its
own native latent dynamics.

## Run the video method

The runner needs PyTorch, NumPy, Pillow, PyYAML, scikit-learn and Matplotlib.
The historical `environment.yml` includes older experiment dependencies.
Current synthetic tests run with PyTorch 2.7.

Place frames at `DATA_ROOT/DATASET/TRAJECTORY_ID/FRAME_ID.png`, splits at
`DATASET/datainfo/data_split_dict_SEED.json`, and aligned labels at
`DATASET/states.npy`. Set `data_filepath` in YAML to `DATA_ROOT`.

```bash
python main.py configs/single_pendulum/vit/config1.yaml --mode check
python main.py configs/single_pendulum/vit/config1.yaml --mode train
python main.py configs/single_pendulum/vit/config1.yaml --mode probe
python main.py configs/single_pendulum/vit_phase2/config1.yaml --mode train
# Open held-out tests only after validation-based parameter selection:
python main.py configs/single_pendulum/vit_phase2/config1.yaml --mode test
```

Configs cover the nine benchmark datasets with complete state labels: single
and double pendulum, elastic pendulum, spring-mass, Duffing, Lorenz63, Roessler,
Van der Pol and simulated double pendulum. Seeds 1–3 are available. Cylindrical
flow has Phase 1 configs; missing full states prevent supervised Phase 2.
Original-paper datasets outside the benchmark are deferred.

Training does not access or export test data by default. Probing and parameter
selection use train/validation trajectories. `eval.py` and `test.py` accept
explicit configurations and checkpoints for final evaluation. Model, data,
context, checkpoint and probe identities are checked.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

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
