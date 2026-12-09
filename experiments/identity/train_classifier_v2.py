
import os
import copy
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from experiments.identity.train_classifier import load_labeled_images

from experiments.identity.inspect_preprocessing import (
    load_image,
    preprocess_versions
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "./models/checkpoints/pokemon_classifier_v2.pth"
CACHE_PATH = "./artifacts/cache/pokemon_preprocessed_v2.npz"

RANDOM_STATE = 42

BATCH_SIZE = 128
EPOCHS = 60
PATIENCE = 12

LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4

NUM_WORKERS = 4
LABEL_SMOOTHING = 0.05

USE_AMP = DEVICE.type == "cuda"

print("Device:", DEVICE)


def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# Preprocessing
# ============================================================

def preprocess_v2(path):

    img = load_image(path)

    versions = preprocess_versions(img)

    # Exclude the binary foreground mask.
    # Keep the original, median, contrast,
    # normalized and normalized original.

    return np.stack(

        [
            versions[0],
            versions[1],
            versions[2],
            versions[4],
            versions[5]
        ],

        axis=0

    ).astype(np.uint8)


def build_image_cache(labeled):

    paths = labeled["image"].astype(str).to_numpy(
        dtype=str
    )

    if os.path.exists(CACHE_PATH):

        print("Loading cached images...")

        with np.load(
            CACHE_PATH,
            allow_pickle=False
        ) as cache:

            cached_paths = cache["paths"]

            if np.array_equal(
                cached_paths,
                paths
            ):

                images = cache["images"]

                if images.shape == (
                    len(paths), 5, 32, 32
                ):

                    print(
                        "Loaded cache:",
                        images.shape
                    )

                    return images

        print("Cache mismatch. Rebuilding.")

    images = np.empty(

        (len(paths), 5, 32, 32),

        dtype=np.uint8

    )

    print("Preprocessing images...")

    for i, path in enumerate(paths):

        images[i] = preprocess_v2(path)

        if (
            (i + 1) % 5000 == 0
            or i + 1 == len(paths)
        ):

            print(
                f"Preprocessed "
                f"{i + 1}/{len(paths)}"
            )

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    np.savez(

        CACHE_PATH,

        images=images,

        paths=paths

    )

    print("Saved cache:", CACHE_PATH)

    print(
        f"Cache memory: "
        f"{images.nbytes / 1024**2:.2f} MB"
    )

    return images


# ============================================================
# Dataset
# ============================================================

class PokemonDataset(Dataset):

    def __init__(
        self,
        images,
        labels,
        indices
    ):

        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        idx = self.indices[index]

        image = torch.from_numpy(
            self.images[idx]
        )

        label = int(self.labels[idx])

        return image, label


# ============================================================
# GPU batch augmentation
# ============================================================

@torch.no_grad()
def augment_batch(x):

    batch_size = x.shape[0]
    device = x.device

    # Random rotations between -45 and +45 degrees.

    angles = (

        torch.rand(batch_size, device=device)
        * 90.0 - 45.0

    ) * np.pi / 180.0

    # Random scaling.

    scales = (

        0.85
        + 0.30 * torch.rand(
            batch_size,
            device=device
        )

    )

    # Random translations.

    tx = (

        torch.rand(batch_size, device=device)
        * 0.24 - 0.12

    )

    ty = (

        torch.rand(batch_size, device=device)
        * 0.24 - 0.12

    )

    cos = torch.cos(angles) / scales
    sin = torch.sin(angles) / scales

    theta = torch.zeros(

        batch_size,
        2,
        3,

        device=device,

        dtype=x.dtype

    )

    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos

    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    # Apply augmentation to 75% of images.

    apply = (
        torch.rand(batch_size, device=device)
        < 0.75
    )

    identity = torch.tensor(

        [
            [1, 0, 0],
            [0, 1, 0]
        ],

        device=device,

        dtype=x.dtype

    ).unsqueeze(0)

    theta = torch.where(

        apply[:, None, None],

        theta,

        identity

    )

    grid = F.affine_grid(

        theta,

        x.shape,

        align_corners=False

    )

    # Estimate background brightness for each
    # image and channel from border pixels.

    borders = torch.cat(

        [
            x[:, :, 0, :],
            x[:, :, -1, :],
            x[:, :, :, 0],
            x[:, :, :, -1]
        ],

        dim=2

    )

    background = borders.median(
        dim=2
    ).values[:, :, None, None]

    # Subtract background before grid sampling
    # so padding resembles the image background.

    x = F.grid_sample(

        x - background,

        grid,

        mode="bilinear",

        padding_mode="zeros",

        align_corners=False

    ) + background

    # Mild brightness and contrast augmentation.

    brightness = (

        torch.rand(
            batch_size, 1, 1, 1,
            device=device
        ) * 0.12 - 0.06

    )

    contrast = (

        0.9 + 0.2 * torch.rand(
            batch_size, 1, 1, 1,
            device=device
        )

    )

    x = x * contrast + brightness

    return x.clamp(-1, 1)


# ============================================================
# Residual block
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):

        super().__init__()

        self.conv1 = nn.Conv2d(

            in_channels,
            out_channels,

            kernel_size=3,
            stride=stride,
            padding=1,

            bias=False

        )

        self.bn1 = nn.BatchNorm2d(
            out_channels
        )

        self.conv2 = nn.Conv2d(

            out_channels,
            out_channels,

            kernel_size=3,
            padding=1,

            bias=False

        )

        self.bn2 = nn.BatchNorm2d(
            out_channels
        )

        if (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(

                nn.Conv2d(

                    in_channels,
                    out_channels,

                    kernel_size=1,
                    stride=stride,

                    bias=False

                ),

                nn.BatchNorm2d(
                    out_channels
                )

            )

        else:

            self.shortcut = nn.Identity()

    def forward(self, x):

        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual

        return F.relu(out, inplace=True)


# ============================================================
# Residual classifier
# ============================================================

class PokemonClassifierV2(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.stem = nn.Sequential(

            nn.Conv2d(

                5, 64,

                kernel_size=3,
                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True)

        )

        self.features = nn.Sequential(

            # 32 x 32

            ResidualBlock(64, 64),
            ResidualBlock(64, 64),

            # 16 x 16

            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),

            # 8 x 8

            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),

            # 4 x 4

            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512)

        )

        # Preserve some spatial information rather
        # than using global average pooling alone.

        self.pool = nn.AdaptiveAvgPool2d(
            (2, 2)
        )

        self.encoder = nn.Sequential(

            nn.Flatten(),

            nn.Linear(512 * 2 * 2, 512),

            nn.LayerNorm(512),

            nn.GELU(),

            nn.Dropout(0.3)

        )

        self.classifier = nn.Linear(

            512,
            num_classes

        )

    def forward(self, x):

        x = self.stem(x)

        x = self.features(x)

        x = self.pool(x)

        x = self.encoder(x)

        return self.classifier(x)


# ============================================================
# Training epoch
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    scaler
):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(

            DEVICE,
            non_blocking=True

        ).float() / 127.5 - 1.0

        labels = labels.to(

            DEVICE,
            non_blocking=True

        )

        images = augment_batch(images)

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            logits = model(images)

            loss = loss_fn(
                logits,
                labels
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0

        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += (
            loss.item() * len(labels)
        )

        total_correct += (

            logits.argmax(dim=1)
            == labels

        ).sum().item()

        total += len(labels)

    return (

        total_loss / total,

        total_correct / total

    )


# ============================================================
# Validation
# ============================================================

@torch.inference_mode()
def evaluate(
    model,
    loader,
    tta=False
):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_top5 = 0
    total = 0

    for images, labels in loader:

        images = images.to(

            DEVICE,
            non_blocking=True

        ).float() / 127.5 - 1.0

        labels = labels.to(

            DEVICE,
            non_blocking=True

        )

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            logits = model(images)

        probabilities = torch.softmax(

            logits.float(),

            dim=1

        )

        if tta:

            # Test several small rotations.
            # Average probabilities, not class IDs.

            angles = [-20, -10, 10, 20]

            borders = torch.cat(

                [
                    images[:, :, 0, :],
                    images[:, :, -1, :],
                    images[:, :, :, 0],
                    images[:, :, :, -1]
                ],

                dim=2

            )

            background = borders.median(
                dim=2
            ).values[:, :, None, None]

            for angle in angles:

                rad = np.deg2rad(angle)

                theta = torch.tensor(

                    [
                        [
                            np.cos(rad),
                            -np.sin(rad),
                            0
                        ],

                        [
                            np.sin(rad),
                            np.cos(rad),
                            0
                        ]
                    ],

                    dtype=images.dtype,

                    device=DEVICE

                ).unsqueeze(0).repeat(

                    len(images), 1, 1

                )

                grid = F.affine_grid(

                    theta,

                    images.shape,

                    align_corners=False

                )

                rotated = F.grid_sample(

                    images - background,

                    grid,

                    mode="bilinear",

                    padding_mode="zeros",

                    align_corners=False

                ) + background

                with torch.autocast(

                    device_type=DEVICE.type,

                    enabled=USE_AMP

                ):

                    rotated_logits = model(
                        rotated
                    )

                probabilities += torch.softmax(

                    rotated_logits.float(),

                    dim=1

                )

            probabilities /= (
                len(angles) + 1
            )

        loss = F.nll_loss(

            probabilities.clamp_min(
                1e-12
            ).log(),

            labels,

            reduction="sum"

        )

        total_loss += loss.item()

        total_correct += (

            probabilities.argmax(dim=1)
            == labels

        ).sum().item()

        top5 = probabilities.topk(

            5,
            dim=1

        ).indices

        total_top5 += (

            top5 == labels[:, None]

        ).any(dim=1).sum().item()

        total += len(labels)

    return (

        total_loss / total,

        total_correct / total,

        total_top5 / total

    )


# ============================================================
# Main
# ============================================================

def main():

    set_seed()

    if DEVICE.type == "cuda":

        torch.backends.cudnn.benchmark = True

    labeled, id_to_class = (
        load_labeled_images()
    )

    num_classes = len(id_to_class)

    labels = labeled["label"].to_numpy(
        dtype=np.int64
    )

    indices = np.arange(
        len(labeled)
    )

    # Exact same split as classifier V1.

    train_indices, val_indices = (
        train_test_split(

            indices,

            test_size=0.15,

            random_state=RANDOM_STATE,

            stratify=labels

        )
    )

    print("Classes:", num_classes)

    print(
        "Training images:",
        len(train_indices)
    )

    print(
        "Validation images:",
        len(val_indices)
    )

    images = build_image_cache(labeled)

    train_dataset = PokemonDataset(

        images,

        labels,

        train_indices

    )

    val_dataset = PokemonDataset(

        images,

        labels,

        val_indices

    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=USE_AMP,

        persistent_workers=NUM_WORKERS > 0

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=USE_AMP,

        persistent_workers=NUM_WORKERS > 0

    )

    model = PokemonClassifierV2(
        num_classes
    ).to(DEVICE)

    print(

        "Parameters:",

        sum(
            p.numel()
            for p in model.parameters()
        )

    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(

            optimizer,

            T_max=EPOCHS,

            eta_min=1e-5

        )
    )

    loss_fn = nn.CrossEntropyLoss(

        label_smoothing=LABEL_SMOOTHING

    )

    scaler = torch.amp.GradScaler(

        DEVICE.type,

        enabled=USE_AMP

    )

    best_loss = float("inf")

    best_accuracy = 0.0
    best_top5 = 0.0
    best_epoch = 0

    best_weights = None

    epochs_without_improvement = 0

    # ========================================================
    # Training
    # ========================================================

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_epoch(

            model,

            train_loader,

            optimizer,

            loss_fn,

            scaler

        )

        val_loss, val_accuracy, val_top5 = evaluate(

            model,

            val_loader

        )

        improved = val_loss < best_loss

        if improved:

            best_loss = float(val_loss)

            best_accuracy = float(
                val_accuracy
            )

            best_top5 = float(val_top5)

            best_epoch = epoch + 1

            best_weights = copy.deepcopy(

                model.state_dict()

            )

            epochs_without_improvement = 0

            # Save immediately in case training
            # is interrupted.

            torch.save({

                "model_state_dict": best_weights,

                "id_to_class": id_to_class,

                "num_classes": num_classes,

                "val_loss": best_loss,

                "val_accuracy": best_accuracy,

                "val_top5": best_top5,

                "epoch": best_epoch,

                "input_channels": 5,

                "architecture": "residual_v2"

            }, MODEL_PATH)

        else:

            epochs_without_improvement += 1

        print(

            f"Epoch {epoch + 1:3d}/{EPOCHS} | "

            f"Train Loss: {train_loss:.4f} | "

            f"Train Acc: {train_accuracy:.2%} | "

            f"Val Loss: {val_loss:.4f} | "

            f"Val Acc: {val_accuracy:.2%} | "

            f"Top5: {val_top5:.2%} | "

            f"LR: "
            f"{optimizer.param_groups[0]['lr']:.6f}"

            + (" *" if improved else "")

        )

        scheduler.step()

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping.")

            break

    # ========================================================
    # Restore best checkpoint
    # ========================================================

    model.load_state_dict(best_weights)

    print("\n" + "=" * 65)
    print("BEST CLASSIFIER V2")
    print("=" * 65)

    print("Best epoch:", best_epoch)

    print(f"Validation loss: {best_loss:.4f}")

    print(f"Validation accuracy: {best_accuracy:.2%}")

    print(f"Validation top5: {best_top5:.2%}")

    print("Saved:", MODEL_PATH)

    # ========================================================
    # Test-time augmentation experiment
    # ========================================================

    print("\nEvaluating test-time augmentation...")

    tta_loss, tta_accuracy, tta_top5 = evaluate(

        model,

        val_loader,

        tta=True

    )

    print("\n" + "=" * 65)
    print("FINAL CLASSIFIER COMPARISON")
    print("=" * 65)

    print(

        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Top5':>12}"
        f"{'Loss':>12}"

    )

    print("-" * 65)

    print(

        f"{'Original classifier':<25}"
        f"{0.74443846:>12.2%}"
        f"{0.8825:>12.2%}"
        f"{1.3012:>12.4f}"

    )

    print(

        f"{'Classifier V2':<25}"
        f"{best_accuracy:>12.2%}"
        f"{best_top5:>12.2%}"
        f"{best_loss:>12.4f}"

    )

    print(

        f"{'Classifier V2 + TTA':<25}"
        f"{tta_accuracy:>12.2%}"
        f"{tta_top5:>12.2%}"
        f"{tta_loss:>12.4f}"

    )

    print(

        f"\nAccuracy improvement: "

        f"{100 * (best_accuracy - 0.74443846):+.2f}"

        " percentage points"

    )

    print(

        f"TTA improvement: "

        f"{100 * (tta_accuracy - best_accuracy):+.2f}"

        " percentage points"

    )


if __name__ == "__main__":

    main()
