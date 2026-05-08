from __future__ import annotations

import argparse
from typing import Dict, List, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn


class ConvStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class FactorBranch(nn.Module):
    def __init__(self, in_channels: int, descriptor_dim: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        self.block1 = ConvStage(in_channels, 128)
        self.block2 = ConvStage(128, 256)
        self.block3 = ConvStage(256, 512)

        head: List[nn.Module] = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(512 * 4 * 4, descriptor_dim))
        self.head = nn.Sequential(*head)

    def forward_features(self, x: Tensor) -> List[Tensor]:
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        return [f1, f2, f3]

    def forward_descriptor(self, features: Sequence[Tensor]) -> Tensor:
        return self.head(features[-1])


class AddBranch(nn.Module):
    def __init__(self, descriptor_dim: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        self.block2 = ConvStage(128, 256)
        self.block3 = ConvStage(256, 512)

        head: List[nn.Module] = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(512 * 4 * 4, descriptor_dim))
        self.head = nn.Sequential(*head)

    def forward(self, multi_factor_features: Sequence[Sequence[Tensor]]) -> Tensor:
        level1 = torch.stack([features[0] for features in multi_factor_features], dim=0).sum(dim=0)
        level2 = self.block2(level1)
        level2 = level2 + torch.stack([features[1] for features in multi_factor_features], dim=0).sum(dim=0)
        level3 = self.block3(level2)
        level3 = level3 + torch.stack([features[2] for features in multi_factor_features], dim=0).sum(dim=0)
        return self.head(level3)


class AllBranch(nn.Module):
    def __init__(self, in_channels: int, descriptor_dim: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        self.block3 = ConvStage(in_channels, 128)
        self.block4a = ConvStage(128, 256)
        self.block4b = ConvStage(256, 512)

        head: List[nn.Module] = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(512 * 4 * 4, descriptor_dim))
        self.head = nn.Sequential(*head)

    def forward(self, x: Tensor) -> Tensor:
        x = self.block3(x)
        x = self.block4a(x)
        x = self.block4b(x)
        return self.head(x)


class SatelliteBranch(nn.Module):
    def __init__(self, descriptor_dim: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvStage(5, 32),
            ConvStage(32, 64),
            ConvStage(64, 128),
            ConvStage(128, 256),
            ConvStage(256, 512),
        )
        head: List[nn.Module] = [nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(512 * 4 * 4, descriptor_dim))
        self.head = nn.Sequential(*head)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.net(x))


class HisBranch(nn.Module):
    def __init__(self, in_dim: int, descriptor_dim: int = 15, dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Linear(in_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(64, descriptor_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ResidualHead(nn.Module):
    def __init__(self, in_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256)
        self.fc2 = nn.Linear(256, 15)
        self.fc3 = nn.Linear(in_dim + 15, 90)
        self.fc4 = nn.Linear(90, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 256)
        self.fc7 = nn.Linear(256, 128)
        self.fc8 = nn.Linear(128, 128)
        self.fc9 = nn.Linear(128, 128)
        self.output = nn.Linear(128, 1)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        shortcut_input = x
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = torch.cat([x, shortcut_input], dim=1)
        x = self.activation(self.fc3(x))
        x = self.activation(self.fc4(x))

        residual = x
        x = self.activation(self.fc5(x))
        x = self.dropout(self.activation(self.fc6(x)))
        x = self.activation(x + residual)

        x = self.activation(self.fc7(x))
        residual = x
        x = self.activation(self.fc8(x))
        x = self.dropout(self.activation(self.fc9(x)))
        x = self.activation(x + residual)
        return self.output(x)


class SampleEncoder(nn.Module):
    def __init__(
        self,
        field20_names: Sequence[str],
        field5_names: Sequence[str],
        satellite_names: Sequence[str],
        use_his: bool,
        his_dim: int = 30,
        descriptor_dim: int = 15,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.field20_names = list(field20_names)
        self.field5_names = list(field5_names)
        self.satellite_names = list(satellite_names)
        self.use_his = use_his
        self.grid_names = self.field20_names + self.field5_names
        self.grid_channels = {name: 20 for name in self.field20_names}
        self.grid_channels.update({name: 5 for name in self.field5_names})

        if not self.field20_names:
            raise ValueError("at least one 20x25x25 factor is required")
        if not self.grid_names and not self.satellite_names and not use_his:
            raise ValueError("at least one input group must be enabled")

        self.factor_branches = nn.ModuleDict(
            {name: FactorBranch(20, descriptor_dim=descriptor_dim, dropout=dropout) for name in self.field20_names}
        )
        self.add_branch = AddBranch(descriptor_dim=descriptor_dim, dropout=dropout)
        self.all_branch = AllBranch(
            in_channels=sum(self.grid_channels.values()),
            descriptor_dim=descriptor_dim,
            dropout=dropout,
        )
        self.satellite_branches = nn.ModuleDict(
            {name: SatelliteBranch(descriptor_dim=descriptor_dim, dropout=dropout) for name in self.satellite_names}
        )
        self.his_branch: Optional[HisBranch] = (
            HisBranch(his_dim, descriptor_dim=descriptor_dim, dropout=dropout) if use_his else None
        )

        descriptor_count = len(self.field20_names) + 2 + len(self.satellite_names) + int(use_his)
        self.descriptor_dim = descriptor_count * descriptor_dim
        self.output_dim = 1
        self.head = ResidualHead(self.descriptor_dim, dropout=dropout)

    def forward(self, x: Mapping[str, Tensor]) -> Tensor:
        missing = [name for name in self.required_inputs if name not in x]
        if missing:
            raise KeyError(f"missing model inputs: {missing}")

        descriptors: List[Tensor] = []
        multi_factor_features: List[List[Tensor]] = []
        for name in self.field20_names:
            features = self.factor_branches[name].forward_features(x[name])
            multi_factor_features.append(features)
            descriptors.append(self.factor_branches[name].forward_descriptor(features))

        descriptors.append(self.add_branch(multi_factor_features))
        descriptors.append(self.all_branch(torch.cat([x[name] for name in self.grid_names], dim=1)))

        for name in self.satellite_names:
            descriptors.append(self.satellite_branches[name](x[name]))

        if self.his_branch is not None:
            descriptors.append(self.his_branch(x["his"]))

        return self.head(torch.cat(descriptors, dim=1))

    @property
    def required_inputs(self) -> List[str]:
        names = self.grid_names + self.satellite_names
        if self.use_his:
            names.append("his")
        return names


class RITCFModel(nn.Module):
    def __init__(
        self,
        field20_names: Sequence[str] = ("u", "v", "pv"),
        field5_names: Sequence[str] = ("sst",),
        satellite_names: Sequence[str] = ("sat",),
        use_his: bool = True,
        his_dim: int = 30,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder_a = SampleEncoder(
            field20_names=field20_names,
            field5_names=field5_names,
            satellite_names=satellite_names,
            use_his=use_his,
            his_dim=his_dim,
            dropout=dropout,
        )
        self.encoder_b = SampleEncoder(
            field20_names=field20_names,
            field5_names=field5_names,
            satellite_names=satellite_names,
            use_his=use_his,
            his_dim=his_dim,
            dropout=dropout,
        )

    def forward(self, input_a: Mapping[str, Tensor], input_b: Mapping[str, Tensor]) -> Tensor:
        emb_a = self.encoder_a(input_a)
        emb_b = self.encoder_b(input_b)
        return torch.sqrt(torch.sum((emb_a - emb_b) ** 2, dim=1, keepdim=True) + 1.0e-8)

    @property
    def required_inputs(self) -> List[str]:
        return self.encoder_a.required_inputs


def build_model(
    field20_names: Sequence[str] = ("u", "v", "pv"),
    field5_names: Sequence[str] = ("sst",),
    satellite_names: Sequence[str] = ("sat",),
    use_his: bool = True,
    his_dim: int = 30,
    dropout: float = 0.0,
) -> RITCFModel:
    return RITCFModel(
        field20_names=field20_names,
        field5_names=field5_names,
        satellite_names=satellite_names,
        use_his=use_his,
        his_dim=his_dim,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def random_batch(model: RITCFModel, batch_size: int = 2, his_dim: int = 30) -> Dict[str, Tensor]:
    batch: Dict[str, Tensor] = {}
    for name in model.encoder_a.field20_names:
        batch[name] = torch.randn(batch_size, 20, 25, 25)
    for name in model.encoder_a.field5_names:
        batch[name] = torch.randn(batch_size, 5, 25, 25)
    for name in model.encoder_a.satellite_names:
        batch[name] = torch.randn(batch_size, 5, 224, 224)
    if model.encoder_a.use_his:
        batch["his"] = torch.randn(batch_size, his_dim)
    return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--field20", nargs="*", default=["u", "v", "pv"])
    parser.add_argument("--field5", nargs="*", default=["sst"])
    parser.add_argument("--satellite", nargs="*", default=["sat"])
    parser.add_argument("--no-his", action="store_true")
    parser.add_argument("--his-dim", type=int, default=30)
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = build_model(
        field20_names=args.field20,
        field5_names=args.field5,
        satellite_names=args.satellite,
        use_his=not args.no_his,
        his_dim=args.his_dim,
        dropout=args.dropout,
    )
    print(model)
    print(f"required inputs: {model.required_inputs}")
    print(f"descriptor dim: {model.encoder_a.descriptor_dim}")
    print(f"encoder output dim: {model.encoder_a.output_dim}")
    print(f"trainable parameters: {count_parameters(model):,}")

    input_a = random_batch(model, batch_size=2, his_dim=args.his_dim)
    input_b = random_batch(model, batch_size=2, his_dim=args.his_dim)
    with torch.no_grad():
        output = model(input_a, input_b)
    print(f"test output shape: {tuple(output.shape)}")


if __name__ == "__main__":
    main()
