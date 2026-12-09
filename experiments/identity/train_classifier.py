
import os
import copy
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from PIL import Image
from scipy.ndimage import median_filter
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Configuration
# ============================================================

DATA_DIR = ""
TRAIN_CSV = "./data/train.csv"
MODEL_PATH = "./models/checkpoints/pokemon_classifier.pth"

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

EPOCHS = 30
PATIENCE = 7
RANDOM_STATE = 42
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print("Device:", DEVICE)


# ============================================================
# Extract identity labels
# ============================================================

def load_labeled_images():

    df = pd.read_csv(TRAIN_CSV)

    first = df[
        ["noisy_image1", "pokemon_id1"]
    ].rename(columns={
        "noisy_image1": "image",
        "pokemon_id1": "id"
    })

    second = df[
        ["noisy_image2", "pokemon_id2"]
    ].rename(columns={
        "noisy_image2": "image",
        "pokemon_id2": "id"
    })

    labeled = pd.concat(
        [first, second],
        ignore_index=True
    ).dropna()

    labeled["id"] = labeled["id"].astype(int)

    # Verify that each image has a consistent label
    conflicts = labeled.groupby("image")["id"].nunique()

    assert conflicts.max() == 1, "Conflicting image labels"

    # Avoid having identical images in train and validation
    labeled = labeled.drop_duplicates(
        subset=["image"]
    ).reset_index(drop=True)

    # Map Pokemon IDs to consecutive class indices
    unique_ids = sorted(labeled["id"].unique())

    id_to_class = {
        int(pid): i
        for i, pid in enumerate(unique_ids)
    }

    labeled["label"] = labeled["id"].map(id_to_class)

    print("Unique labeled images:", len(labeled))
    print("Number of classes:", len(unique_ids))

    return labeled, id_to_class


# ============================================================
# Image preprocessing
# ============================================================

def preprocess(img_path):

    with Image.open(img_path) as image:
        img = np.array(
            image.convert("L"),
            dtype=np.uint8
        )

    assert img.shape == (32, 32)

    median = median_filter(img, size=3)

    # Store as uint8 to reduce RAM usage
    return np.stack([img, median], axis=0)


def cache_images(labeled):

    images = np.empty(
        (len(labeled), 2, 32, 32),
        dtype=np.uint8
    )

    print("Caching images...")

    for i, path in enumerate(labeled["image"]):

        # Same path convention as the visualization code
        full_path = os.path.join(DATA_DIR, path)

        images[i] = preprocess(full_path)

        if (i + 1) % 10000 == 0:
            print(f"Cached {i + 1}/{len(labeled)}")

    print(
        f"Cache size: {images.nbytes / 1024**2:.1f} MB"
    )

    return torch.from_numpy(images)


# ============================================================
# Dataset
# ============================================================

class PokemonIdentityDataset(Dataset):

    def __init__(self, images, labels, indices):

        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        index = self.indices[idx]

        img = self.images[index]

        # uint8 [0, 255] -> float32 [-1, 1]
        img = img.float() / 127.5 - 1.0

        label = self.labels[index]

        return img, label


# ============================================================
# CNN classifier
# ============================================================

def conv_block(in_channels, out_channels):

    return nn.Sequential(

        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),

        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),

        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.MaxPool2d(2)
    )


class PokemonClassifier(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.encoder = nn.Sequential(

            # 2 x 32 x 32 -> 64 x 16 x 16
            conv_block(2, 64),

            # 64 x 16 x 16 -> 128 x 8 x 8
            conv_block(64, 128),

            # 128 x 8 x 8 -> 256 x 4 x 4
            conv_block(128, 256),

            nn.Flatten(),

            nn.Linear(256 * 4 * 4, 512),

            nn.LayerNorm(512),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        embedding = self.encoder(x)

        logits = self.classifier(embedding)

        return logits


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def validate(model, loader, loss_fn):

    model.eval()

    total_loss = 0.0
    total_examples = 0

    correct_top1 = 0
    correct_top5 = 0

    for images, labels in loader:

        images = images.to(
            DEVICE, non_blocking=True
        )

        labels = labels.to(
            DEVICE, non_blocking=True
        )

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP
        ):
            logits = model(images)
            loss = loss_fn(logits, labels)

        total_loss += loss.item() * len(labels)
        total_examples += len(labels)

        # Top-1 accuracy
        predictions = logits.argmax(dim=1)

        correct_top1 += (
            predictions == labels
        ).sum().item()

        # Top-5 accuracy
        top5 = logits.topk(5, dim=1).indices

        correct_top5 += (
            top5 == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

    return (
        total_loss / total_examples,
        correct_top1 / total_examples,
        correct_top5 / total_examples
    )


# ============================================================
# Training
# ============================================================

def train(model, train_loader, val_loader, id_to_class):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    loss_fn = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_val_loss = float("inf")
    best_weights = None

    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_examples = 0
        correct = 0

        for batch_idx, (images, labels) in enumerate(
            train_loader
        ):

            images = images.to(
                DEVICE, non_blocking=True
            )

            labels = labels.to(
                DEVICE, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):

                logits = model(images)

                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * len(labels)
            total_examples += len(labels)

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            if (batch_idx + 1) % 200 == 0:

                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {batch_idx + 1}/{len(train_loader)} | "
                    f"Loss: {total_loss / total_examples:.4f} | "
                    f"Acc: {correct / total_examples:.2%}"
                )

        train_loss = total_loss / total_examples
        train_acc = correct / total_examples

        val_loss, val_acc, val_top5 = validate(
            model, val_loader, loss_fn
        )

        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}\n"
            f"Train Loss: {train_loss:.4f}\n"
            f"Train Accuracy: {train_acc:.2%}\n"
            f"Val Loss: {val_loss:.4f}\n"
            f"Val Top-1: {val_acc:.2%}\n"
            f"Val Top-5: {val_top5:.2%}\n"
            f"LR: {lr:.6f}\n"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": best_weights,
                "id_to_class": id_to_class,
                "num_classes": len(id_to_class),
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_top5": val_top5,
                "epoch": epoch + 1
            }, MODEL_PATH)

            print("Saved new best model!\n")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping.")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return model


# ============================================================
# Main
# ============================================================

def main():

    labeled, id_to_class = load_labeled_images()

    indices = np.arange(len(labeled))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=labeled["label"]
    )

    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))

    # Both datasets share the same cached image tensor
    images = cache_images(labeled)

    labels = torch.tensor(
        labeled["label"].values,
        dtype=torch.long
    )

    train_dataset = PokemonIdentityDataset(
        images, labels, train_indices
    )

    val_dataset = PokemonIdentityDataset(
        images, labels, val_indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    model = PokemonClassifier(
        num_classes=len(id_to_class)
    ).to(DEVICE)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters())
    )

    model = train(
        model,
        train_loader,
        val_loader,
        id_to_class
    )

    loss, acc, top5 = validate(
        model,
        val_loader,
        nn.CrossEntropyLoss()
    )

    print("\nFINAL RESULTS")
    print(f"Validation loss: {loss:.4f}")
    print(f"Top-1 accuracy: {acc:.2%}")
    print(f"Top-5 accuracy: {top5:.2%}")
    print(f"Model saved to: {MODEL_PATH}")

    return model


if __name__ == "__main__":
    model = main()
