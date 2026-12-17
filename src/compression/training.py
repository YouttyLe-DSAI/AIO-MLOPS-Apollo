"""One training loop for the teacher, the distilled student and the fine-tuning after pruning.

Same recipe as the baseline (SGD, cosine schedule, best validation epoch kept). The test set is never
read here.
"""
from __future__ import annotations

import copy
import time

import torch
from torch.nn import functional as F

from src.baseline.common import seed_all


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor, temperature: float,
                      alpha: float) -> torch.Tensor:
    """alpha * T^2 * KL(teacher || student) at temperature T + (1 - alpha) * cross-entropy (Hinton et al., 2015)."""
    soft = F.kl_div(F.log_softmax(student / temperature, 1), F.log_softmax(teacher / temperature, 1),
                    reduction="batchmean", log_target=True)
    return alpha * temperature ** 2 * soft + (1 - alpha) * F.cross_entropy(student, labels)


@torch.inference_mode()
def accuracy(model, data, split: str, batch_size: int) -> float:
    model.eval()
    correct = total = 0
    for x, y in data.batches(split, batch_size):
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total


def fit(model, data, c: dict, stage: dict, *, teacher=None, on_epoch=None) -> tuple[dict, list[dict]]:
    """Train `model` in place and load its best validation epoch. Returns (summary, history)."""
    device = data.device
    amp = device == "cuda" and c["precision"] == "amp-fp16"
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=stage["lr"], momentum=stage["momentum"], weight_decay=stage["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage["epochs"])
    scaler = torch.amp.GradScaler(device, enabled=amp)
    best, best_epoch, best_state, history = -1.0, 0, None, []
    started = time.monotonic()
    for epoch in range(stage["epochs"]):
        seed_all(c["seed"] + epoch)
        model.train()
        tick, loss_sum, correct, count = time.monotonic(), 0.0, 0, 0
        lr = opt.param_groups[0]["lr"]
        for x, y in data.train_batches(c["batch_size"], c["seed"] + epoch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                logits = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        target = teacher(x)
            logits = logits.float()
            loss = (F.cross_entropy(logits, y) if teacher is None
                    else distillation_loss(logits, target.float(), y, stage["temperature"], stage["alpha"]))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
            count += len(y)
        sched.step()
        val = accuracy(model, data, "validation", c["eval_batch_size"])
        row = {"epoch": epoch + 1, "lr": lr, "train_loss": float(loss_sum) / count, "train_accuracy": int(correct) / count,
               "val_accuracy": val, "epoch_seconds": time.monotonic() - tick}
        if not row["train_loss"] < float("inf"):
            raise RuntimeError(f"Training diverged at epoch {epoch + 1}")
        history.append(row)
        if val > best:
            best, best_epoch, best_state = val, epoch + 1, copy.deepcopy(model.state_dict())
        if on_epoch:
            on_epoch(row)
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val_accuracy": best, "best_epoch": best_epoch, "epochs": stage["epochs"],
            "training_seconds": time.monotonic() - started}, history
