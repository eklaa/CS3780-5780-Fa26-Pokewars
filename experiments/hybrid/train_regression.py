
import os
import copy
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from experiments.identity.train_classifier import (
    PokemonClassifier,
    preprocess,
    load_labeled_images
)


# ============================================================
# Configuration
# ============================================================

DATA_DIR = ""
TRAIN_CSV = "./data/train.csv"

CLASSIFIER_PATH = "./models/checkpoints/pokemon_classifier.pth"
REGRESSOR_PATH = "./models/checkpoints/pokemon_regressor.pth"

BATCH_SIZE = 512
ENCODER_BATCH_SIZE = 256

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

EPOCHS = 40
PATIENCE = 7
RANDOM_STATE = 42

BASELINE_RMSE = 4.382900214041612

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("Device:", DEVICE)


# ============================================================
# Load pretrained encoder
# ============================================================

def load_encoder():

    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE
    )

    model = PokemonClassifier(
        num_classes=checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    encoder = model.encoder

    # Freeze the encoder
    for param in encoder.parameters():
        param.requires_grad = False

    encoder.eval()

    print("Loaded pretrained encoder")
    print("Classifier accuracy:", checkpoint["val_accuracy"])

    return encoder


# ============================================================
# Leakage-aware regression split
# ============================================================

def split_data(df):

    labeled, _ = load_labeled_images()

    labeled_paths = set(labeled["image"])

    all_paths = set(df["noisy_image1"]) | set(
        df["noisy_image2"]
    )

    # Images that were never used by the classifier
    unseen_paths = sorted(all_paths - labeled_paths)

    rng = np.random.default_rng(RANDOM_STATE)

    rng.shuffle(unseen_paths)

    # Reserve half of the previously unlabeled images
    # as potential regression validation images
    n_holdout = len(unseen_paths) // 2

    holdout = set(unseen_paths[:n_holdout])

    first_heldout = df["noisy_image1"].isin(holdout)
    second_heldout = df["noisy_image2"].isin(holdout)

    # Neither image may appear in the holdout
    train_mask = ~first_heldout & ~second_heldout

    # Both images must be unseen during training
    val_mask = first_heldout & second_heldout

    train_df = df[train_mask].reset_index(drop=True)
    val_df = df[val_mask].reset_index(drop=True)

    print("\nREGRESSION SPLIT")
    print("Training rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print(
        "Excluded mixed rows:",
        len(df) - len(train_df) - len(val_df)
    )

    if len(val_df) == 0:
        raise ValueError("Validation split is empty")

    baseline = np.sqrt(
        np.mean((val_df["result"] - 5.0) ** 2)
    )

    print(f"Validation constant baseline: {baseline:.4f}")

    return train_df, val_df


# ============================================================
# Extract and cache embeddings
# ============================================================

@torch.inference_mode()
def extract_embeddings(encoder, paths):

    encoder.eval()

    embeddings = torch.empty(
        (len(paths), 512),
        dtype=torch.float32
    )

    print("\nExtracting image embeddings...")

    for start in range(
        0, len(paths), ENCODER_BATCH_SIZE
    ):

        end = min(
            start + ENCODER_BATCH_SIZE,
            len(paths)
        )

        batch = []

        for path in paths[start:end]:

            full_path = os.path.join(DATA_DIR, path)

            img = preprocess(full_path)

            batch.append(img)

        batch = np.stack(batch)

        batch = torch.from_numpy(batch).to(DEVICE)

        # Same normalization as classifier training
        batch = batch.float() / 127.5 - 1.0

        z = encoder(batch)

        embeddings[start:end] = z.cpu()

        if (
            (start // ENCODER_BATCH_SIZE) % 50 == 0
            or end == len(paths)
        ):
            print(f"Encoded {end}/{len(paths)}")

    print(
        "Embedding cache:",
        embeddings.numel() * 4 / 1024**2,
        "MB"
    )

    return embeddings


# ============================================================
# Battle dataset
# ============================================================

class BattleDataset(Dataset):

    def __init__(self, df, embeddings, path_to_index):

        self.embeddings = embeddings

        self.indices1 = torch.tensor(
            df["noisy_image1"].map(
                path_to_index
            ).values,
            dtype=torch.long
        )

        self.indices2 = torch.tensor(
            df["noisy_image2"].map(
                path_to_index
            ).values,
            dtype=torch.long
        )

        self.targets = torch.tensor(
            df["result"].values,
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.targets)

    def __getitem__(self, idx):

        z1 = self.embeddings[self.indices1[idx]]
        z2 = self.embeddings[self.indices2[idx]]

        return z1, z2, self.targets[idx]


# ============================================================
# Regression head
# ============================================================

class BattleRegressor(nn.Module):

    def __init__(self):

        super().__init__()

        self.head = nn.Sequential(

            nn.Linear(512 * 4, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, z1, z2):

        features = torch.cat(
            [
                z1,
                z2,
                z1 - z2,
                z1 * z2
            ],
            dim=1
        )

        output = self.head(features)

        # Restrict predictions to [0, 10]
        output = 10.0 * torch.sigmoid(output)

        return output.squeeze(-1)


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def evaluate(model, loader):

    model.eval()

    squared_error = 0.0
    n = 0

    for z1, z2, targets in loader:

        z1 = z1.to(DEVICE)
        z2 = z2.to(DEVICE)
        targets = targets.to(DEVICE)

        predictions = model(z1, z2)

        squared_error += (
            (predictions - targets) ** 2
        ).sum().item()

        n += len(targets)

    return np.sqrt(squared_error / n)


# ============================================================
# Train regression head
# ============================================================

def train(model, train_loader, val_loader):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    loss_fn = nn.MSELoss()

    best_rmse = float("inf")
    best_weights = None

    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        model.train()

        total_squared_error = 0.0
        n = 0

        for z1, z2, targets in train_loader:

            z1 = z1.to(DEVICE)
            z2 = z2.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(z1, z2)

            loss = loss_fn(predictions, targets)

            loss.backward()

            optimizer.step()

            total_squared_error += (
                loss.item() * len(targets)
            )

            n += len(targets)

        train_rmse = np.sqrt(
            total_squared_error / n
        )

        val_rmse = evaluate(model, val_loader)

        estimated_score = 100 * (
            1 - val_rmse / BASELINE_RMSE
        )

        scheduler.step(val_rmse)

        lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}\n"
            f"Train RMSE: {train_rmse:.4f}\n"
            f"Val RMSE: {val_rmse:.4f}\n"
            f"Estimated Kaggle score: {estimated_score:.2f}\n"
            f"LR: {lr:.6f}"
        )

        if val_rmse < best_rmse:

            best_rmse = val_rmse

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": best_weights,
                "val_rmse": val_rmse,
                "epoch": epoch + 1
            }, REGRESSOR_PATH)

            print("Saved new best regressor!")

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

    df = pd.read_csv(TRAIN_CSV)

    train_df, val_df = split_data(df)

    encoder = load_encoder()

    used_df = pd.concat(
        [train_df, val_df],
        ignore_index=True
    )

    paths = sorted(
        set(used_df["noisy_image1"]) |
        set(used_df["noisy_image2"])
    )

    path_to_index = {
        path: i
        for i, path in enumerate(paths)
    }

    print("Unique images to encode:", len(paths))

    embeddings = extract_embeddings(
        encoder, paths
    )

    train_dataset = BattleDataset(
        train_df,
        embeddings,
        path_to_index
    )

    val_dataset = BattleDataset(
        val_df,
        embeddings,
        path_to_index
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    model = BattleRegressor().to(DEVICE)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters())
    )

    model = train(
        model,
        train_loader,
        val_loader
    )

    final_rmse = evaluate(model, val_loader)

    final_score = 100 * (
        1 - final_rmse / BASELINE_RMSE
    )

    print("\nFINAL RESULTS")
    print(f"Validation RMSE: {final_rmse:.4f}")
    print(f"Estimated Kaggle score: {final_score:.2f}")
    print(f"Model saved to: {REGRESSOR_PATH}")

    return model


if __name__ == "__main__":
    model = main()
