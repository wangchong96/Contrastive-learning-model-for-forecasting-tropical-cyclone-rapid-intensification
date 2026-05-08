from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

try:
    from .model import RITCFModel, build_model
    from .train import apply_normalization, channel_first, find_npy, metrics_from_counts
except ImportError:
    from model import RITCFModel, build_model
    from train import apply_normalization, channel_first, find_npy, metrics_from_counts

"""
python evaluate.py \
  --data-dir .\code1\data \
  --checkpoint .\checkpoints\best_model.pt \
  --votes 10 \
  --min-ri-votes 6 \
  --batch-size 256

"""

ArrayDict = Dict[str, np.ndarray]
TensorDict = Dict[str, Tensor]


class TestPairDataset(Dataset):
    def __init__(self, input_a: ArrayDict, input_b: ArrayDict) -> None:
        self.input_a = input_a
        self.input_b = input_b
        self.length = len(next(iter(input_a.values())))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[TensorDict, TensorDict]:
        a = {key: torch.from_numpy(value[idx]).float() for key, value in self.input_a.items()}
        b = {key: torch.from_numpy(value[idx]).float() for key, value in self.input_b.items()}
        return a, b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--votes", type=int, default=10)
    parser.add_argument("--min-ri-votes", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_test_split(data_dir: Path, split: str, checkpoint: Mapping) -> Tuple[ArrayDict, ArrayDict, np.ndarray]:
    input_a: ArrayDict = {}
    input_b: ArrayDict = {}
    for name in checkpoint["field20"]:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 20).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 20).astype(np.float32)
    for name in checkpoint["field5"]:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 5).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 5).astype(np.float32)
    for name in checkpoint["satellite"]:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 5).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 5).astype(np.float32)
    if checkpoint["use_his"]:
        input_a["his"] = np.load(find_npy(data_dir, split, "his", "A")).astype(np.float32)
        input_b["his"] = np.load(find_npy(data_dir, split, "his", "B")).astype(np.float32)

    try:
        label_path = find_npy(data_dir, split, "label", None)
    except FileNotFoundError:
        label_path = find_npy(data_dir, split, "y", None)
    label = np.load(label_path).astype(np.float32).reshape(-1)
    return input_a, input_b, label


def flatten_votes(input_a: ArrayDict, input_b: ArrayDict, label: np.ndarray, votes: int) -> Tuple[ArrayDict, ArrayDict, np.ndarray, int]:
    first = next(iter(input_a.values()))
    if first.ndim >= 5 and first.shape[1] == votes:
        event_count = first.shape[0]
        flat_a = {key: value.reshape((event_count * votes,) + value.shape[2:]) for key, value in input_a.items()}
        flat_b = {key: value.reshape((event_count * votes,) + value.shape[2:]) for key, value in input_b.items()}
        event_label = label.reshape(event_count, -1)[:, 0] if label.size != event_count else label
        return flat_a, flat_b, event_label, event_count

    if len(first) % votes != 0:
        raise ValueError(f"test pair count {len(first)} is not divisible by votes={votes}")
    event_count = len(first) // votes
    event_label = label.reshape(event_count, -1)[:, 0] if label.size != event_count else label
    return input_a, input_b, event_label, event_count


def to_device(batch: Mapping[str, Tensor], device: torch.device) -> TensorDict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def predict_distances(model: RITCFModel, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    distances = []
    for input_a, input_b in loader:
        input_a = to_device(input_a, device)
        input_b = to_device(input_b, device)
        distances.append(model(input_a, input_b).detach().cpu().numpy().reshape(-1))
    return np.concatenate(distances, axis=0)


def voting_metrics(distance: np.ndarray, label: np.ndarray, threshold: float, votes: int, min_ri_votes: int) -> Dict[str, float]:
    distance = distance.reshape(-1, votes)
    ri_votes = np.sum(distance < threshold, axis=1)
    pred_ri = ri_votes >= min_ri_votes
    true_ri = label.reshape(-1) < 0.5

    hit = int(np.sum(true_ri & pred_ri))
    false_alarm = int(np.sum(~true_ri & pred_ri))
    miss = int(np.sum(true_ri & ~pred_ri))
    correct_negative = int(np.sum(~true_ri & ~pred_ri))
    metrics = metrics_from_counts(hit, false_alarm, miss, correct_negative)
    metrics.update(
        {
            "hit": hit,
            "false_alarm": false_alarm,
            "miss": miss,
            "correct_negative": correct_negative,
            "event_count": int(len(label)),
            "mean_ri_votes": float(np.mean(ri_votes)),
        }
    )
    return metrics


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    threshold = float(checkpoint.get("threshold", 0.5) if args.threshold is None else args.threshold)

    input_a, input_b, label = load_test_split(Path(args.data_dir), "test", checkpoint)
    split = (input_a, input_b, label)
    apply_normalization(split, checkpoint["normalization"])
    input_a, input_b, label, event_count = flatten_votes(input_a, input_b, label, args.votes)

    dataset = TestPairDataset(input_a, input_b)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    device = torch.device(args.device)
    model = build_model(
        field20_names=checkpoint["field20"],
        field5_names=checkpoint["field5"],
        satellite_names=checkpoint["satellite"],
        use_his=checkpoint["use_his"],
        his_dim=checkpoint["his_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    distance = predict_distances(model, loader, device)
    metrics = voting_metrics(distance, label, threshold, args.votes, args.min_ri_votes)

    print(
        f"test_events={event_count} "
        f"POD={metrics['POD']:.4f} "
        f"FARate={metrics['FARate']:.4f} "
        f"hit={metrics['hit']} "
        f"false_alarm={metrics['false_alarm']} "
        f"miss={metrics['miss']} "
        f"correct_negative={metrics['correct_negative']} "
        f"mean_RI_votes={metrics['mean_ri_votes']:.4f}"
    )


if __name__ == "__main__":
    main()
