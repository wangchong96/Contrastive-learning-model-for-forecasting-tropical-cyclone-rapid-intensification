from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

try:
    from .model import RITCFModel, build_model
except ImportError:
    from model import RITCFModel, build_model

"""
example:

python train.py \
  --data-dir .\data \
  --save-path .\checkpoints\best_model.pt \
  --field20 u v pv \
  --field5 sst \
  --satellite sat \
  --his-dim 30 \
  --epochs 60 \
  --batch-size 256 \
  --lr 0.0001

data file named:
    train_u_A.npy
    train_u_B.npy
    train_v_A.npy
    train_v_B.npy
    train_pv_A.npy
    train_pv_B.npy
    ...

"""

ArrayDict = Dict[str, np.ndarray]
TensorDict = Dict[str, Tensor]


class PairDataset(Dataset):
    def __init__(self, input_a: ArrayDict, input_b: ArrayDict, label: np.ndarray) -> None:
        self.input_a = input_a
        self.input_b = input_b
        self.label = label.astype(np.float32).reshape(-1, 1)
        n = len(self.label)
        for group_name, group in (("input_a", input_a), ("input_b", input_b)):
            for key, value in group.items():
                if len(value) != n:
                    raise ValueError(f"{group_name}[{key}] length={len(value)}, label length={n}")

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, idx: int) -> Tuple[TensorDict, TensorDict, Tensor]:
        a = {key: torch.from_numpy(value[idx]).float() for key, value in self.input_a.items()}
        b = {key: torch.from_numpy(value[idx]).float() for key, value in self.input_b.items()}
        y = torch.from_numpy(self.label[idx]).float()
        return a, b, y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="directory containing split_factor_A/B.npy files")
    parser.add_argument("--save-path", default="checkpoints/best_model.pt")
    parser.add_argument("--field20", nargs="*", default=["u", "v", "pv"], help="20x25x25 factors")
    parser.add_argument("--field5", nargs="*", default=["sst"], help="5x25x25 factors")
    parser.add_argument("--satellite", nargs="*", default=["sat"], help="5x224x224 factors")
    parser.add_argument("--no-his", action="store_true")
    parser.add_argument("--his-dim", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def factor_names(args: argparse.Namespace) -> Sequence[str]:
    names = list(args.field20) + list(args.field5) + list(args.satellite)
    if not args.no_his:
        names.append("his")
    return names


def find_npy(data_dir: Path, split: str, name: str, side: Optional[str] = None) -> Path:
    side_tokens = {
        "A": ["A", "a", "inputA", "input_A", "InputA", "Input_A"],
        "B": ["B", "b", "inputB", "input_B", "InputB", "Input_B"],
        None: [""],
    }[side]

    candidates = []
    for token in side_tokens:
        if token:
            candidates.extend(
                [
                    data_dir / f"{split}_{name}_{token}.npy",
                    data_dir / f"{split}_{token}_{name}.npy",
                    data_dir / split / f"{name}_{token}.npy",
                    data_dir / split / f"{token}_{name}.npy",
                ]
            )
        else:
            candidates.extend(
                [
                    data_dir / f"{split}_{name}.npy",
                    data_dir / split / f"{name}.npy",
                ]
            )
    for path in candidates:
        if path.exists():
            return path
    joined = ", ".join(str(path) for path in candidates[:4])
    raise FileNotFoundError(f"cannot find {split} {name} {side or ''} npy, tried: {joined} ...")


def channel_first(array: np.ndarray, channels: int) -> np.ndarray:
    if array.ndim == 5:
        if array.shape[2] == channels:
            return array
        if array.shape[-1] == channels:
            return np.transpose(array, (0, 1, 4, 2, 3))
        return array
    if array.ndim < 4:
        return array
    if array.shape[1] == channels:
        return array
    if array.shape[-1] == channels:
        axes = [0, array.ndim - 1] + list(range(1, array.ndim - 1))
        return np.transpose(array, axes)
    return array


def load_split(data_dir: Path, split: str, args: argparse.Namespace) -> Tuple[ArrayDict, ArrayDict, np.ndarray]:
    input_a: ArrayDict = {}
    input_b: ArrayDict = {}
    for name in args.field20:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 20).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 20).astype(np.float32)
    for name in args.field5:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 5).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 5).astype(np.float32)
    for name in args.satellite:
        input_a[name] = channel_first(np.load(find_npy(data_dir, split, name, "A")), 5).astype(np.float32)
        input_b[name] = channel_first(np.load(find_npy(data_dir, split, name, "B")), 5).astype(np.float32)
    if not args.no_his:
        input_a["his"] = np.load(find_npy(data_dir, split, "his", "A")).astype(np.float32)
        input_b["his"] = np.load(find_npy(data_dir, split, "his", "B")).astype(np.float32)

    try:
        label_path = find_npy(data_dir, split, "label", None)
    except FileNotFoundError:
        label_path = find_npy(data_dir, split, "y", None)
    label = np.load(label_path).astype(np.float32).reshape(-1)
    return input_a, input_b, label


def normalization_stats(*splits: Tuple[ArrayDict, ArrayDict, np.ndarray]) -> Dict[str, Tuple[float, float]]:
    stats: Dict[str, Tuple[float, float]] = {}
    keys = splits[0][0].keys()
    for key in keys:
        arrays = []
        for input_a, input_b, _ in splits:
            arrays.append(input_a[key])
            arrays.append(input_b[key])
        min_value = min(float(np.nanmin(x)) for x in arrays)
        max_value = max(float(np.nanmax(x)) for x in arrays)
        stats[key] = (min_value, max_value)
    return stats


def apply_normalization(split: Tuple[ArrayDict, ArrayDict, np.ndarray], stats: Mapping[str, Tuple[float, float]]) -> None:
    input_a, input_b, _ = split
    for key, (min_value, max_value) in stats.items():
        denom = max(max_value - min_value, 1.0e-6)
        input_a[key] = ((input_a[key] - min_value) / denom).astype(np.float32)
        input_b[key] = ((input_b[key] - min_value) / denom).astype(np.float32)


def to_device(batch: Mapping[str, Tensor], device: torch.device) -> TensorDict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def confusion_from_distance(distance: np.ndarray, label: np.ndarray, threshold: float) -> Tuple[int, int, int, int]:
    true_ri = label.reshape(-1) < 0.5
    pred_ri = distance.reshape(-1) < threshold
    hit = int(np.sum(true_ri & pred_ri))
    false_alarm = int(np.sum(~true_ri & pred_ri))
    miss = int(np.sum(true_ri & ~pred_ri))
    correct_negative = int(np.sum(~true_ri & ~pred_ri))
    return hit, false_alarm, miss, correct_negative


def metrics_from_counts(hit: int, false_alarm: int, miss: int, correct_negative: int) -> Dict[str, float]:
    pod = hit / (hit + miss) if (hit + miss) else 0.0
    farate = false_alarm / (false_alarm + correct_negative) if (false_alarm + correct_negative) else 0.0
    return {"POD": pod, "FARate": farate}


def run_epoch(
    model: RITCFModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0
    all_distance = []
    all_label = []

    for input_a, input_b, label in loader:
        input_a = to_device(input_a, device)
        input_b = to_device(input_b, device)
        label = label.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            distance = model(input_a, input_b)
            loss = criterion(distance, label)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = len(label)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_count += batch_size
        all_distance.append(distance.detach().cpu().numpy())
        all_label.append(label.detach().cpu().numpy())

    distance_np = np.concatenate(all_distance, axis=0)
    label_np = np.concatenate(all_label, axis=0)
    hit, false_alarm, miss, correct_negative = confusion_from_distance(distance_np, label_np, threshold)
    metrics = metrics_from_counts(hit, false_alarm, miss, correct_negative)
    metrics["loss"] = total_loss / max(total_count, 1)
    return metrics


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    train_split = load_split(data_dir, "train", args)
    val_split = load_split(data_dir, "val", args)
    test_split = load_split(data_dir, "test", args)

    stats = normalization_stats(train_split)
    apply_normalization(train_split, stats)
    apply_normalization(val_split, stats)
    apply_normalization(test_split, stats)

    train_loader = DataLoader(
        PairDataset(*train_split),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        PairDataset(*val_split),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    device = torch.device(args.device)
    model = build_model(
        field20_names=args.field20,
        field5_names=args.field5,
        satellite_names=args.satellite,
        use_his=not args.no_his,
        his_dim=args.his_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, args.threshold, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, args.threshold)

        print(
            f"Epoch {epoch:03d} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"train_POD={train_metrics['POD']:.4f} "
            f"train_FARate={train_metrics['FARate']:.4f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_POD={val_metrics['POD']:.4f} "
            f"val_FARate={val_metrics['FARate']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "field20": list(args.field20),
                    "field5": list(args.field5),
                    "satellite": list(args.satellite),
                    "use_his": not args.no_his,
                    "his_dim": args.his_dim,
                    "threshold": args.threshold,
                    "normalization": stats,
                    "best_val_loss": best_val_loss,
                },
                save_path,
            )
            print(f"Saved best model to {save_path}")


if __name__ == "__main__":
    main()
