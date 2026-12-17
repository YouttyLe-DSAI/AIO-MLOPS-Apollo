"""Structured pruning: whole channels are removed, so the network really is smaller.

torch-pruning follows the residual connections (DepGraph), so layers that are added together lose the
same channels. The evidence the Charter asks for (parameters, MACs, channels before and after) is
measured on the model itself with the same tool on both sides.
"""
from __future__ import annotations

import torch
import torch_pruning as tp
from torch import nn


def size_of(model: nn.Module) -> dict:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    macs, params = tp.utils.count_ops_and_params(model, torch.zeros(1, 3, 32, 32, device=device))
    model.train(was_training)
    return {"params": int(params), "macs": int(macs),
            "channels": {name: m.out_channels for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}}


def prune(model: nn.Module, ratio: float, round_to: int) -> dict:
    """Remove the `ratio` least important channels of every group (group L2 norm), in place."""
    device = next(model.parameters()).device
    model.eval()
    before = size_of(model)
    pruner = tp.pruner.MagnitudePruner(model, torch.zeros(1, 3, 32, 32, device=device),
                                       importance=tp.importance.MagnitudeImportance(p=2), pruning_ratio=ratio,
                                       round_to=round_to, ignored_layers=[model.fc])  # the 10 classes stay
    pruner.step()
    after = size_of(model)
    if not (after["params"] < before["params"] and after["macs"] < before["macs"]):
        raise RuntimeError("Pruning did not make the architecture smaller")
    return {"tool": f"torch-pruning {tp.__version__}", "input": [1, 3, 32, 32], "ratio": ratio, "round_to": round_to,
            "before": before, "after": after,
            "params_removed": 1 - after["params"] / before["params"], "macs_removed": 1 - after["macs"] / before["macs"]}
