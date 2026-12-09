
import copy
import os
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# Configuration
# ============================================================

TRAIN_CSV = "./data/train.csv"
CHECKPOINT_DIR = "./models/checkpoints"

BATCH_SIZE = 1024
LEARNING_RATE = 0.003
WEIGHT_DECAY = 1e-4

EPOCHS = 100
PATIENCE = 10

EMBED_DIM = 32
RANDOM_STATE = 42

BASELINE_RMSE = 4.382900214041612

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


def set_seed():

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)


set_seed()


# ============================================================
# Load labeled battle data
# ============================================================

def load_data():

    df = pd.read_csv(TRAIN_CSV)

    df = df.dropna(
        subset=["pokemon_id1", "pokemon_id2", "result"]
    ).copy()

    df["pokemon_id1"] = df["pokemon_id1"].astype(int)
    df["pokemon_id2"] = df["pokemon_id2"].astype(int)

    df = df.reset_index(drop=True)

    unique_ids = sorted(
        set(df["pokemon_id1"]) |
        set(df["pokemon_id2"])
    )

    id_to_class = {
        int(pid): i
        for i, pid in enumerate(unique_ids)
    }

    df["id1"] = df["pokemon_id1"].map(id_to_class)
    df["id2"] = df["pokemon_id2"].map(id_to_class)

    print("Labeled battle rows:", len(df))
    print("Number of Pokemon:", len(unique_ids))

    return df, id_to_class


# ============================================================
# Split by unordered matchup
# ============================================================

def split_data(df):

    a = df["id1"].to_numpy()
    b = df["id2"].to_numpy()

    n_classes = max(a.max(), b.max()) + 1

    # A vs B and B vs A belong to the same group.
    groups = (
        np.minimum(a, b) * n_classes
        + np.maximum(a, b)
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(df, groups=groups)
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    print("\nDATA SPLIT")
    print("Training rows:", len(train_df))
    print("Validation rows:", len(val_df))

    train_ids = (
        set(train_df["id1"]) |
        set(train_df["id2"])
    )

    val_ids = (
        set(val_df["id1"]) |
        set(val_df["id2"])
    )

    print(
        "Validation Pokemon absent from training:",
        len(val_ids - train_ids)
    )

    return train_df, val_df


def make_loader(df, shuffle):

    id1 = torch.tensor(
        df["id1"].values,
        dtype=torch.long
    )

    id2 = torch.tensor(
        df["id2"].values,
        dtype=torch.long
    )

    targets = torch.tensor(
        df["result"].values,
        dtype=torch.float32
    )

    dataset = TensorDataset(id1, id2, targets)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )


# ============================================================
# Model 1: Strength difference
# ============================================================

class StrengthModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.strength = nn.Embedding(
            num_classes, 1
        )

        nn.init.zeros_(self.strength.weight)

    def forward(self, id1, id2):

        s1 = self.strength(id1).squeeze(-1)
        s2 = self.strength(id2).squeeze(-1)

        return 5.0 + s1 - s2


# ============================================================
# Model 2: Matrix factorization
# ============================================================

class MatrixFactorization(nn.Module):

    def __init__(self, num_classes, dim):

        super().__init__()

        self.strength = nn.Embedding(
            num_classes, 1
        )

        self.offense = nn.Embedding(
            num_classes, dim
        )

        self.defense = nn.Embedding(
            num_classes, dim
        )

        nn.init.zeros_(self.strength.weight)

        nn.init.normal_(
            self.offense.weight,
            std=0.1
        )

        nn.init.normal_(
            self.defense.weight,
            std=0.1
        )

    def forward(self, id1, id2):

        s1 = self.strength(id1).squeeze(-1)
        s2 = self.strength(id2).squeeze(-1)

        u1 = self.offense(id1)
        v2 = self.defense(id2)

        interaction = (u1 * v2).sum(dim=1)

        return 5.0 + s1 - s2 + interaction


# ============================================================
# Model 3: Learned embeddings + MLP
# ============================================================

class EmbeddingMLP(nn.Module):

    def __init__(self, num_classes, dim):

        super().__init__()

        self.embedding = nn.Embedding(
            num_classes, dim
        )

        nn.init.normal_(
            self.embedding.weight,
            std=0.1
        )

        self.head = nn.Sequential(

            nn.Linear(dim * 4, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 1)
        )

    def forward(self, id1, id2):

        e1 = self.embedding(id1)
        e2 = self.embedding(id2)

        features = torch.cat(
            [
                e1,
                e2,
                e1 - e2,
                e1 * e2
            ],
            dim=1
        )

        output = self.head(features)

        return (
            10.0 * torch.sigmoid(output)
        ).squeeze(-1)


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, loader):

    model.eval()

    total_squared_error = 0.0
    n = 0

    for id1, id2, targets in loader:

        id1 = id1.to(DEVICE)
        id2 = id2.to(DEVICE)
        targets = targets.to(DEVICE)

        predictions = model(id1, id2)

        predictions = predictions.clamp(0, 10)

        total_squared_error += (
            (predictions - targets) ** 2
        ).sum().item()

        n += len(targets)

    return np.sqrt(total_squared_error / n)


# ============================================================
# Training
# ============================================================

def train_model(
    name,
    model,
    train_loader,
    val_loader,
    id_to_class
):

    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    loss_fn = nn.MSELoss()

    best_rmse = float("inf")
    best_weights = None
    best_epoch = 0

    epochs_without_improvement = 0

    print("\n" + "=" * 60)
    print("TRAINING:", name)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("=" * 60)

    for epoch in range(EPOCHS):

        model.train()

        total_squared_error = 0.0
        n = 0

        for id1, id2, targets in train_loader:

            id1 = id1.to(DEVICE)
            id2 = id2.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(id1, id2)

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

        val_rmse = evaluate(
            model, val_loader
        )

        scheduler.step(val_rmse)

        improved = val_rmse < best_rmse

        if improved:

            best_rmse = val_rmse
            best_epoch = epoch + 1

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            (epoch + 1) % 5 == 0
            or epoch == 0
            or improved
        ):

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Train RMSE: {train_rmse:.4f} | "
                f"Val RMSE: {val_rmse:.4f}"
                + (" *" if improved else "")
            )

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping.")
            break

    model.load_state_dict(best_weights)

    torch.save({
        "model_name": name,
        "model_state_dict": best_weights,
        "num_classes": len(id_to_class),
        "id_to_class": id_to_class,
        "embedding_dim": EMBED_DIM,
        "val_rmse": best_rmse,
        "epoch": best_epoch
    }, os.path.join(CHECKPOINT_DIR, f"{name}.pth"))

    print(f"\nBest RMSE: {best_rmse:.4f}")
    print(f"Best epoch: {best_epoch}")

    return model, best_rmse


# ============================================================
# Main
# ============================================================

def main():

    df, id_to_class = load_data()

    num_classes = len(id_to_class)

    train_df, val_df = split_data(df)

    train_loader = make_loader(
        train_df, shuffle=True
    )

    val_loader = make_loader(
        val_df, shuffle=False
    )

    # Constant baseline
    baseline = np.sqrt(
        np.mean(
            (val_df["result"].values - 5.0) ** 2
        )
    )

    print(
        f"\nConstant baseline RMSE: {baseline:.4f}"
    )

    results = {
        "Constant baseline": baseline
    }

    experiments = [

        (
            "strength_model",
            lambda: StrengthModel(num_classes)
        ),

        (
            "matrix_factorization",
            lambda: MatrixFactorization(
                num_classes, EMBED_DIM
            )
        ),

        (
            "embedding_mlp",
            lambda: EmbeddingMLP(
                num_classes, EMBED_DIM
            )
        )
    ]

    for name, build_model in experiments:

        set_seed()

        model = build_model()

        model, rmse = train_model(
            name,
            model,
            train_loader,
            val_loader,
            id_to_class
        )

        results[name] = rmse

    print("\n" + "=" * 65)
    print("FINAL COMPARISON: GROUND-TRUTH IDS")
    print("=" * 65)

    print(
        f"{'Model':<25}"
        f"{'RMSE':>12}"
        f"{'Score equiv.':>15}"
    )

    print("-" * 65)

    for name, rmse in sorted(
        results.items(),
        key=lambda item: item[1]
    ):

        score = 100 * (
            1 - rmse / BASELINE_RMSE
        )

        print(
            f"{name:<25}"
            f"{rmse:>12.4f}"
            f"{score:>15.2f}"
        )


if __name__ == "__main__":
    main()
