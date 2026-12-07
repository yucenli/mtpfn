"""Hierarchical transformer for multi-task prediction."""

import torch
from torch import nn
from .hierarchical import HierarchicalTaskEncoder
from .bar_distribution import FullSupportBarDistribution


class MTPFN(nn.Module):
    def __init__(self, config, borders):
        super().__init__()
        self.config = dict(config)
        width = config["emsize"]
        self.x_encoder = nn.Linear(config["num_features"], width)
        self.y_encoder = nn.Linear(1, width)
        self.encoder = HierarchicalTaskEncoder(
            nlayers=config["n_layers"],
            meta_tokens=1,
            d_model=width,
            nhead=config["nhead"],
            dim_feedforward=config["nhid"],
            dropout=0.0,
            activation="gelu",
            pre_norm=False,
        )
        # Initialize attention and feedforward weights, with zero biases and unit norm scales.
        for name, parameter in self.encoder.named_parameters():
            if "bias" in name:
                nn.init.zeros_(parameter)
            elif "attn" in name:
                nn.init.xavier_uniform_(parameter)
            elif "norm" in name:
                nn.init.ones_(parameter)
            elif "linear1" in name:
                nn.init.kaiming_normal_(parameter, nonlinearity="relu")
            elif "linear2" in name:
                nn.init.xavier_uniform_(parameter)
        self.criterion = FullSupportBarDistribution(borders)
        self.decoder = nn.Sequential(
            nn.Linear(width, config["nhid"]),
            nn.GELU(),
            nn.Linear(config["nhid"], len(borders) - 1),
        )

    def forward(self, x, tasks, context_y, context_length):
        if x.ndim != 3 or tasks.shape != x.shape[:2]:
            raise ValueError(
                "Expected x [sequence,batch,features], tasks [sequence,batch]"
            )
        if not 0 < context_length < len(x):
            raise ValueError("Context must be nonempty and leave query points")
        if x.shape[-1] > self.config["num_features"]:
            raise ValueError("Input has more features than this checkpoint supports")
        if context_y.shape[0] < context_length:
            raise ValueError("Missing context labels")
        # Standardize unit-cube features and pad unused dimensions with zeros.
        features = (x - 0.5) / (1 / 12) ** 0.5
        features = nn.functional.pad(
            features, (0, self.config["num_features"] - x.shape[-1])
        )
        encoded = self.x_encoder(features)
        labels = self.y_encoder(context_y[:context_length].unsqueeze(-1))
        encoded = torch.cat(
            [encoded[:context_length] + labels, encoded[context_length:]], 0
        )
        hidden = self.encoder(encoded, tasks.unsqueeze(-1), src_mask=context_length)
        return self.decoder(hidden[context_length:])


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("format_version") != 1:
        raise ValueError(
            "Expected release checkpoint format 1; legacy weights require explicit conversion"
        )
    model = MTPFN(saved["config"], saved["state_dict"]["criterion.borders"]).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()
