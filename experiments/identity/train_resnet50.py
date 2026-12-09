
import argparse
import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.model_selection import train_test_split

from experiments.identity.train_classifier_v2 import (
    load_labeled_images,
    build_image_cache,
    PokemonDataset,
    set_seed,
)

DEVICE = torch.device("cuda")
MODEL_PATH = "models/checkpoints/pokemon_classifier_resnet50.pth"


class PokemonResNet50(nn.Module):
    def __init__(self, num_classes, pretrained=True, size=96):
        super().__init__()
        self.size = size

        weights = (
            ResNet50_Weights.IMAGENET1K_V2
            if pretrained else None
        )

        self.model = resnet50(weights=weights)
        self.model.fc = nn.Linear(
            self.model.fc.in_features, num_classes
        )

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406])
            .view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225])
            .view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = x[:, :3].float() / 255.0

        if self.training:
            n = x.shape[0]
            angle = (
                torch.rand(n, device=x.device) * 20 - 10
            ) * np.pi / 180

            scale = (
                0.95 + 0.10 * torch.rand(n, device=x.device)
            )

            theta = torch.zeros(n, 2, 3, device=x.device)
            theta[:, 0, 0] = angle.cos() * scale
            theta[:, 0, 1] = -angle.sin() * scale
            theta[:, 1, 0] = angle.sin() * scale
            theta[:, 1, 1] = angle.cos() * scale

            theta[:, :, 2] = (
                torch.rand(n, 2, device=x.device) - 0.5
            ) * 0.08

            grid = F.affine_grid(
                theta, x.shape, align_corners=False
            )

            x = F.grid_sample(
                x, grid,
                padding_mode="border",
                align_corners=False
            )

            brightness = (
                torch.rand(n, 1, 1, 1, device=x.device)
                - 0.5
            ) * 0.08

            x = (x + brightness).clamp(0, 1)

        x = F.interpolate(
            x,
            size=(self.size, self.size),
            mode="bilinear",
            align_corners=False
        )

        x = (x - self.mean) / self.std
        x = x.contiguous(memory_format=torch.channels_last)

        return self.model(x)


@torch.no_grad()
def update_ema(ema, model, decay):
    torch._foreach_lerp_(
        list(ema.parameters()),
        list(model.parameters()),
        1.0 - decay
    )

    for target, source in zip(
        ema.buffers(), model.buffers()
    ):
        if target.is_floating_point():
            target.lerp_(source, 1.0 - decay)
        else:
            target.copy_(source)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    loss_sum = 0
    correct = 0
    top5 = 0
    total = 0

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = F.cross_entropy(logits, y)

        pred = logits.topk(5, dim=1).indices

        loss_sum += loss.item() * len(y)
        correct += (pred[:, 0] == y).sum().item()
        top5 += (
            pred == y[:, None]
        ).any(dim=1).sum().item()
        total += len(y)

    return (
        loss_sum / total,
        correct / total,
        top5 / total
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    set_seed(42)

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    labeled, mapping = load_labeled_images()
    labels = labeled["label"].to_numpy(dtype=np.int64)

    train_idx, val_idx = train_test_split(
        np.arange(len(labels)),
        test_size=0.15,
        random_state=42,
        stratify=labels
    )

    print("Classes:", len(mapping))
    print("Train images:", len(train_idx))
    print("Val images:", len(val_idx))

    images = build_image_cache(labeled)

    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )

    train_loader = DataLoader(
        PokemonDataset(images, labels, train_idx),
        shuffle=True,
        **loader_args
    )

    val_loader = DataLoader(
        PokemonDataset(images, labels, val_idx),
        shuffle=False,
        **loader_args
    )

    model = PokemonResNet50(
        len(mapping),
        pretrained=True,
        size=args.size
    ).to(
        DEVICE,
        memory_format=torch.channels_last
    )

    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)

    backbone = [
        p for name, p in model.named_parameters()
        if not name.startswith("model.fc.")
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": args.lr * 0.3},
            {"params": model.model.fc.parameters(),
             "lr": args.lr}
        ],
        weight_decay=0.05
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.lr * 0.3, args.lr],
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=10,
        final_div_factor=100
    )

    scaler = torch.amp.GradScaler("cuda")

    best = float("inf")
    global_step = 0

    print("Starting pretrained ResNet50 training")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()

        total = 0
        correct = 0
        loss_sum = 0

        for step, (x, y) in enumerate(train_loader, 1):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(
                    logits, y, label_smoothing=0.05
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1

            decay = min(
                0.999,
                (1 + global_step) / (10 + global_step)
            )

            update_ema(ema, model, decay)

            total += len(y)
            loss_sum += loss.item() * len(y)
            correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

            if step % 100 == 0:
                elapsed = time.time() - start

                print(
                    f"Epoch {epoch} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss {loss_sum / total:.4f} | "
                    f"Acc {correct / total:.2%} | "
                    f"{total / elapsed:.0f} img/s",
                    flush=True
                )

        val_loss, val_acc, val_top5 = evaluate(
            ema, val_loader
        )

        if val_loss < best:
            best = val_loss

            torch.save(
                {
                    "model_state_dict": ema.state_dict(),
                    "id_to_class": mapping,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_top5": val_top5,
                    "architecture": "resnet50_pretrained",
                    "size": args.size,
                    "input_channels": 3
                },
                MODEL_PATH + ".tmp"
            )

            os.replace(
                MODEL_PATH + ".tmp", MODEL_PATH
            )

            saved = " [SAVED]"
        else:
            saved = ""

        elapsed = time.time() - start

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss {loss_sum / total:.4f} | "
            f"Train Acc {correct / total:.2%} | "
            f"Val Loss {val_loss:.4f} | "
            f"Val Acc {val_acc:.2%} | "
            f"Top5 {val_top5:.2%} | "
            f"Time {elapsed / 60:.1f} min"
            f"{saved}",
            flush=True
        )


if __name__ == "__main__":
    main()
