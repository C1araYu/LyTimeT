"""Compatibility routing for ordinary evaluation command lines."""
from pathlib import Path

import yaml


VIDEO_MODELS = {"vit-tide", "vit-tide-2"}


def dispatch_evaluation(argv):
    """Return false for CNN configs; route video configs before heavy imports."""
    if not argv or argv[0].startswith("-"):
        return False
    with Path(argv[0]).open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or cfg.get("model_name") not in VIDEO_MODELS:
        return False
    from .runner import main
    if len(argv) == 1 or argv[1].startswith("--"):
        args = list(argv)
        if "--mode" not in args:
            args += ["--mode", "test"]
        main(args)
        return True
    if len(argv) != 4:
        raise ValueError("Use eval.py CONFIG --checkpoint CHECKPOINT.pt, or main.py CONFIG --mode test")
    config, high_checkpoint, refined_checkpoint, old_mode = argv
    if old_mode not in {"eval-eval", "eval-encoder-decoder-train", "eval-refine-train", "eval-vit-gather"}:
        raise ValueError("This old evaluation mode has no video-model equivalent; use main.py CONFIG --mode test/probe/validate")
    selected = high_checkpoint if cfg["model_name"] == "vit-tide" else refined_checkpoint
    args = [config, "--mode", "test"]
    if selected not in {"NA", "None", "none"}:
        checkpoint = Path(selected).expanduser().resolve()
        if checkpoint.is_dir():
            checkpoint = checkpoint / "best.pt"
        if checkpoint.suffix != ".pt" or not checkpoint.is_file():
            raise ValueError("Video models require a new versioned .pt checkpoint (or directory containing best.pt). "
                             "Old variational .ckpt weights are incompatible; train with main.py CONFIG --mode train.")
        args += ["--checkpoint", str(checkpoint)]
    main(args)
    return True
