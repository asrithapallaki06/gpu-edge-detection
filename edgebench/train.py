"""Train the U-Net on BSDS500."""
import time

import torch
import torch.nn.functional as F

from edgebench.data import EdgeCrops
from edgebench.methods import UNet


def balanced_bce(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Class-balanced cross-entropy (from the HED paper).

    Edges are under 10% of pixels, so without weighting the model learns to predict
    "no edge" everywhere. Pixels labeled 2 (annotators disagree) are ignored.
    """
    valid = (label != 2).float()
    pos = (label == 1).float()
    n_pos, n_neg = pos.sum(), (valid - pos).sum()
    weight = valid * torch.where(pos == 1, n_neg / (n_pos + n_neg), 1.1 * n_pos / (n_pos + n_neg))
    return F.binary_cross_entropy_with_logits(logits, pos, weight=weight, reduction="sum") / logits.shape[0]


def train(images, gts, epochs: int = 40, crop: int = 320, batch: int = 8, lr: float = 1e-3,
          device: str = "cuda", log=print) -> tuple[UNet, dict]:
    """Train with AdamW, a one-cycle learning rate, and mixed precision on the GPU."""
    model = UNet().to(device)
    loader = torch.utils.data.DataLoader(EdgeCrops(images, gts, crop), batch_size=batch, shuffle=True,
                                         num_workers=2, drop_last=True, pin_memory=device == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    losses, start = [], time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                loss = balanced_bce(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        losses.append(round(total / len(loader), 2))
        log(f"epoch {epoch + 1:>2}/{epochs}  loss {losses[-1]:.1f}  ({time.time() - start:.0f}s)")
    info = {"epochs": epochs, "train_minutes": round((time.time() - start) / 60, 1), "loss_history": losses,
            "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    return model, info
