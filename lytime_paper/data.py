"""Individual-frame clips with explicit trajectory/frame identity and split checks."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class FrameClipDataset(Dataset):
    """Load contiguous clips without pairing images or shifting their labels.

    ``data_root`` contains ``dataset/trajectory_id/frame_id.png``. Split files
    are read from that dataset's ``datainfo`` directory, or the repository's
    ``datainfo/dataset``. Labels are never opened unless ``target_file`` is set.
    Numeric label arrays must have shape [trajectory, frame, variable]. For a
    dictionary .npy file, callers must explicitly select ``target_fields``.
    """

    def __init__(self, data_root, dataset, seed, split, clip_length, stride=None,
                 image_size=(128, 128), target_file=None, target_fields=None,
                 split_file=None, foreground_mask_dir=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if clip_length is not None and int(clip_length) < 2:
            raise ValueError("clip_length must be at least two frames")
        self.data_root = Path(data_root).expanduser().resolve()
        self.dataset, self.seed, self.split = dataset, int(seed), split
        self.dataset_root = self.data_root / dataset
        self.foreground_mask_root = None
        if foreground_mask_dir is not None:
            masks = Path(foreground_mask_dir).expanduser()
            self.foreground_mask_root = masks if masks.is_absolute() else self.dataset_root / masks
            if not self.foreground_mask_root.is_dir():
                raise FileNotFoundError(f"Missing foreground-mask directory: {self.foreground_mask_root}")
        self.clip_length = None if clip_length is None else int(clip_length)
        self.stride = self.clip_length if stride is None else int(stride)
        if self.clip_length is None and stride is not None:
            raise ValueError("Full-trajectory loading does not use a stride")
        if self.clip_length is not None and not 1 <= self.stride <= self.clip_length:
            raise ValueError("stride must be between one and clip_length")
        self.image_size = tuple(int(v) for v in image_size)
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("image_size must contain positive height and width")
        candidates = ([Path(split_file)] if split_file else [
            self.dataset_root / "datainfo" / f"data_split_dict_{seed}.json",
            self.data_root / "datainfo" / dataset / f"data_split_dict_{seed}.json",
            Path(__file__).resolve().parents[1] / "datainfo" / dataset /
            f"data_split_dict_{seed}.json",
        ])
        self.split_file = next((p for p in candidates if p.is_file()), None)
        if self.split_file is None:
            raise FileNotFoundError(f"No split file found; checked {candidates}")
        with self.split_file.open() as handle:
            raw_splits = json.load(handle)
        if not all(k in raw_splits for k in ("train", "val", "test")):
            raise ValueError("Split file must define train, val, and test")
        self.splits = {k: [int(v) for v in raw_splits[k]] for k in ("train", "val", "test")}
        seen = set()
        for name, values in self.splits.items():
            if len(values) != len(set(values)) or seen.intersection(values):
                raise ValueError(f"Duplicate or overlapping trajectory IDs in {name} split")
            if any(v < 0 for v in values):
                raise ValueError("Trajectory IDs must be non-negative")
            seen.update(values)
        self.trajectory_ids = tuple(self.splits[split])
        if not self.trajectory_ids:
            raise ValueError(f"The {split} split contains no trajectories")
        self.targets = None
        self.target_fields = target_fields
        self.target_file = None
        if target_file is not None:
            label_path = self.dataset_root / "states.npy" if str(target_file) == "auto" else Path(target_file)
            if not label_path.is_absolute():
                label_path = self.dataset_root / label_path
            if not label_path.is_file():
                raise FileNotFoundError(f"Physical targets are required: {label_path}")
            self.target_file = label_path.resolve()
            try:
                targets = np.load(label_path, allow_pickle=False)
            except ValueError:
                if not target_fields or not all(isinstance(v, str) for v in target_fields):
                    raise ValueError("Dictionary target files require explicit named target_fields") from None
                raw = np.load(label_path, allow_pickle=True)
                if raw.shape != () or not isinstance(raw.item(), dict):
                    raise ValueError("Unsupported target file format")
                mapping = raw.item()
                missing = set(target_fields) - set(mapping)
                if missing:
                    raise ValueError(f"Missing physical target fields: {sorted(missing)}")
                targets = np.stack([mapping[name] for name in target_fields], axis=-1)
            else:
                if target_fields is not None:
                    if not all(isinstance(v, int) for v in target_fields):
                        raise ValueError("Numeric target arrays require integer target_fields")
                    targets = targets[..., target_fields]
            if targets.ndim != 3 or targets.shape[-1] < 1:
                raise ValueError("Physical targets must have shape [trajectory, frame, variable]")
            self.targets = np.asarray(targets, dtype=np.float32)
        self.clips = []
        for trajectory in self.trajectory_ids:
            folder = self.dataset_root / str(trajectory)
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing trajectory directory: {folder}")
            frames = {}
            for path in folder.iterdir():
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"} and path.stem.isdigit():
                    frame = int(path.stem)
                    if frame in frames:
                        raise ValueError(f"Duplicate frame ID {frame} in {folder}")
                    frames[frame] = path
            frame_ids = sorted(frames)
            clip_length = len(frame_ids) if self.clip_length is None else self.clip_length
            if clip_length < 2 or len(frame_ids) < clip_length:
                raise ValueError(f"Trajectory {trajectory} has {len(frame_ids)} frames; needs {clip_length}")
            if any(b != a + 1 for a, b in zip(frame_ids, frame_ids[1:])):
                raise ValueError(f"Missing frame within trajectory {trajectory}; clips must be contiguous")
            if self.foreground_mask_root is not None:
                for frame in frame_ids:
                    mask_path = self.foreground_mask_root / str(trajectory) / f"{frame}.png"
                    if not mask_path.is_file():
                        raise FileNotFoundError(f"Missing foreground mask for exact frame ID: {mask_path}")
            if self.targets is not None:
                if trajectory >= len(self.targets) or frame_ids[-1] >= self.targets.shape[1]:
                    raise ValueError(f"Physical targets do not cover trajectory {trajectory}'s frame IDs")
                if not np.isfinite(self.targets[trajectory, frame_ids]).all():
                    raise ValueError(f"Non-finite physical targets in trajectory {trajectory}")
            last_start = len(frame_ids) - clip_length
            starts = list(range(0, last_start + 1, self.stride or clip_length))
            if starts[-1] != last_start:
                starts.append(last_start)
            for start in starts:
                selected = frame_ids[start:start + clip_length]
                self.clips.append((trajectory, tuple(selected), tuple(frames[t] for t in selected)))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        trajectory, frame_ids, paths = self.clips[index]
        frames = []
        for path in paths:
            with Image.open(path) as image:
                resampling = getattr(Image, "Resampling", Image)
                image = image.convert("RGB").resize((self.image_size[1], self.image_size[0]), resampling.BILINEAR)
                array = np.array(image, dtype=np.float32, copy=True) / 255.0
            frames.append(torch.from_numpy(array).permute(2, 0, 1))
        item = {"frames": torch.stack(frames),
                "ids": torch.tensor([[trajectory, frame] for frame in frame_ids], dtype=torch.long)}
        if self.foreground_mask_root is not None:
            masks = []
            for frame in frame_ids:
                mask_path = self.foreground_mask_root / str(trajectory) / f"{frame}.png"
                with Image.open(mask_path) as mask:
                    resampling = getattr(Image, "Resampling", Image)
                    mask = mask.convert("L").resize((self.image_size[1], self.image_size[0]), resampling.NEAREST)
                    array = np.array(mask, dtype=np.float32, copy=True) / 255.0
                masks.append(torch.from_numpy(array).unsqueeze(0))
            item["foreground_mask"] = torch.stack(masks)
        if self.targets is not None:
            item["targets"] = torch.from_numpy(self.targets[trajectory, list(frame_ids)].copy())
        return item
