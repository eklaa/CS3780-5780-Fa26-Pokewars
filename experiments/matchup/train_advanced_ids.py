
import copy
import random
import numpy as np
import torch
import torch.nn as nn

from experiments.matchup.train_id_models import (
    load_data,
    split_data,
    make_loader,
    evaluate
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LEARNING_RATE = 0.003
WEIGHT_DECAY = 1e-4

EPOCHS = 150
PATIENCE = 15

RANDOM_STATE = 42
BASELINE_RMSE = 4.382900214041612


def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Model 1: Sigmoid matrix factorization
# ============================================================

class SigmoidMF(nn.Module):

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
            self.offense.weight, std=0.1
        )

        nn.init.normal_(
            self.defense.weight, std=0.1
        )

    def forward(self, id1, id2):

        s1 = self.strength(id1).squeeze(-1)
        s2 = self.strength(id2).squeeze(-1)

        u1 = self.offense(id1)
        v2 = self.defense(id2)

        interaction = (u1 * v2).sum(dim=1)

        advantage = s1 - s2 + interaction

        return 10.0 * torch.sigmoid(advantage)


# ============================================================
# Model 2: Larger embedding MLP
# ============================================================

class AdvancedMLP(nn.Module):

    def __init__(
        self,
        num_classes,
        dim,
        antisymmetric=False
    ):

        super().__init__()

        self.antisymmetric = antisymmetric

        self.embedding = nn.Embedding(
            num_classes, dim
        )

        nn.init.normal_(
            self.embedding.weight, std=0.1
        )

        self.head = nn.Sequential(

            nn.Linear(dim * 4, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.GELU(),

            nn.Linear(64, 1)
        )

    def raw_score(self, e1, e2):

        features = torch.cat(
            [
                e1,
                e2,
                e1 - e2,
                e1 * e2
            ],
            dim=1
        )

        return self.head(features).squeeze(-1)

    def forward(self, id1, id2):

        e1 = self.embedding(id1)
        e2 = self.embedding(id2)

        forward_score = self.raw_score(e1, e2)

        if self.antisymmetric:

            reverse_score = self.raw_score(e2, e1)

            advantage = (
                forward_score - reverse_score
            )

        else:

            advantage = forward_score

        return 10.0 * torch.sigmoid(advantage)


# ============================================================
# Training
# ============================================================

def train_model(
    name,
    model,
    dim,
    antisymmetric,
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
        patience=5
    )

    loss_fn = nn.MSELoss()

    best_rmse = float("inf")
    best_epoch = 0
    best_weights = None

    epochs_without_improvement = 0

    print("\n" + "=" * 65)
    print("TRAINING:", name)
    print("Embedding dimension:", dim)
    print("Antisymmetric:", antisymmetric)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("=" * 65)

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

            loss = loss_fn(
                predictions,
                targets
            )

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

            best_rmse = float(val_rmse)
            best_epoch = epoch + 1

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            improved
            or (epoch + 1) % 10 == 0
            or epoch == 0
        ):

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Train RMSE: {train_rmse:.4f} | "
                f"Val RMSE: {val_rmse:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f}"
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
        "embedding_dim": dim,
        "antisymmetric": antisymmetric,
        "val_rmse": float(best_rmse),
        "epoch": best_epoch

    }, f"models/checkpoints/{name}.pth")

    print("\nBest epoch:", best_epoch)
    print(f"Best RMSE: {best_rmse:.4f}")
    print(f"Saved checkpoint: models/checkpoints/{name}.pth")

    return model, best_rmse


# ============================================================
# Generate validation predictions
# ============================================================

@torch.inference_mode()
def get_predictions(model, loader):

    model.eval()

    predictions = []
    targets_all = []

    for id1, id2, targets in loader:

        id1 = id1.to(DEVICE)
        id2 = id2.to(DEVICE)

        output = model(id1, id2).clamp(0, 10)

        predictions.append(output.cpu().numpy())
        targets_all.append(targets.numpy())

    return (
        np.concatenate(predictions),
        np.concatenate(targets_all)
    )


# ============================================================
# Main
# ============================================================

def main():

    set_seed()

    df, id_to_class = load_data()

    num_classes = len(id_to_class)

    train_df, val_df = split_data(df)

    train_loader = make_loader(
        train_df, shuffle=True
    )

    val_loader = make_loader(
        val_df, shuffle=False
    )

    experiments = [

        (
            "sigmoid_mf_32",
            SigmoidMF,
            32,
            False
        ),

        (
            "sigmoid_mf_64",
            SigmoidMF,
            64,
            False
        ),

        (
            "antisymmetric_mlp_32",
            AdvancedMLP,
            32,
            True
        ),

        (
            "antisymmetric_mlp_64",
            AdvancedMLP,
            64,
            True
        ),

        (
            "advanced_mlp_64",
            AdvancedMLP,
            64,
            False
        ),

        (
            "advanced_mlp_128",
            AdvancedMLP,
            128,
            False
        )
    ]

    results = {}

    all_predictions = {}

    for name, model_class, dim, anti in experiments:

        set_seed()

        if model_class == SigmoidMF:

            model = model_class(
                num_classes, dim
            )

        else:

            model = model_class(
                num_classes,
                dim,
                antisymmetric=anti
            )

        model, error = train_model(
            name,
            model,
            dim,
            anti,
            train_loader,
            val_loader,
            id_to_class
        )

        results[name] = error

        predictions, targets = get_predictions(
            model,
            val_loader
        )

        all_predictions[name] = predictions

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # Exploratory ensemble evaluation
    # ========================================================

    ranked_models = sorted(
        results,
        key=results.get
    )

    for k in [2, 3, 4, 6]:

        selected = ranked_models[:k]

        ensemble = np.mean(
            [
                all_predictions[name]
                for name in selected
            ],
            axis=0
        )

        error = np.sqrt(
            np.mean(
                (ensemble - targets) ** 2
            )
        )

        results[f"ensemble_top_{k}"] = error

        print(f"\nEnsemble top {k}:")
        print(selected)
        print(f"RMSE: {error:.4f}")

    # ========================================================
    # Final results
    # ========================================================

    results["old_embedding_mlp"] = 1.4923
    results["old_matrix_factorization"] = 1.9187
    results["old_strength_model"] = 3.6591

    print("\n" + "=" * 70)
    print("FINAL COMPARISON: ADVANCED ID MODELS")
    print("=" * 70)

    print(
        f"{'Model':<32}"
        f"{'RMSE':>12}"
        f"{'Score equiv.':>16}"
    )

    print("-" * 70)

    for name, error in sorted(
        results.items(),
        key=lambda item: item[1]
    ):

        score = 100 * (
            1 - error / BASELINE_RMSE
        )

        print(
            f"{name:<32}"
            f"{error:>12.4f}"
            f"{score:>16.2f}"
        )


if __name__ == "__main__":
    main()
