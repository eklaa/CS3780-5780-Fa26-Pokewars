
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

CHECKPOINT_DIR = "./models/checkpoints"
EXISTING_MODEL_PATH = f"{CHECKPOINT_DIR}/antisymmetric_mlp_32.pth"

print("Device:", DEVICE)


def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Antisymmetric embedding MLP
# ============================================================

class AdvancedMLP(nn.Module):

    def __init__(
        self,
        num_classes,
        dim,
        antisymmetric=True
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
    seed,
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
    print("Random seed:", seed)
    print("Antisymmetric:", True)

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

        val_rmse = float(
            evaluate(model, val_loader)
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
        "antisymmetric": True,
        "seed": seed,
        "val_rmse": float(best_rmse),
        "epoch": best_epoch

    }, f"{CHECKPOINT_DIR}/{name}.pth")

    print("\nBest epoch:", best_epoch)
    print(f"Best RMSE: {best_rmse:.4f}")
    print(f"Saved checkpoint: {CHECKPOINT_DIR}/{name}.pth")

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

        predictions.append(
            output.cpu().numpy()
        )

        targets_all.append(
            targets.cpu().numpy()
        )

    return (
        np.concatenate(predictions),
        np.concatenate(targets_all)
    )


# ============================================================
# Load existing best model
# ============================================================

def load_existing_model(id_to_class):

    checkpoint = torch.load(
        EXISTING_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    assert checkpoint["id_to_class"] == id_to_class

    model = AdvancedMLP(
        num_classes=len(id_to_class),
        dim=checkpoint["embedding_dim"],
        antisymmetric=True
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded existing antisymmetric model.")
    print(
        "Previous validation RMSE:",
        checkpoint["val_rmse"]
    )

    return model


# ============================================================
# Ensemble evaluation
# ============================================================

def evaluate_ensembles(
    results,
    all_predictions,
    targets
):

    ranked_models = sorted(
        all_predictions.keys(),
        key=lambda name: results[name]
    )

    ensemble_results = {}
    ensemble_configs = {}

    print("\n" + "=" * 70)
    print("ENSEMBLE EXPERIMENTS")
    print("=" * 70)

    # --------------------------------------------------------
    # Ensembles of top-performing models
    # --------------------------------------------------------

    for k in range(2, len(ranked_models) + 1):

        selected = ranked_models[:k]

        ensemble = np.mean(
            [
                all_predictions[name]
                for name in selected
            ],
            axis=0
        )

        error = float(
            np.sqrt(
                np.mean(
                    (ensemble - targets) ** 2
                )
            )
        )

        ensemble_name = f"ensemble_top_{k}"

        ensemble_results[ensemble_name] = error

        ensemble_configs[ensemble_name] = {
            "models": selected,
            "weights": [1.0 / k] * k
        }

        print(f"\nEnsemble top {k}:")
        print(selected)
        print(f"RMSE: {error:.4f}")

    # --------------------------------------------------------
    # Ensemble of all 32-dimensional seeds
    # --------------------------------------------------------

    seed_models = [

        "anti_mlp_32_seed42",
        "anti_mlp_32_seed123",
        "anti_mlp_32_seed456"

    ]

    ensemble = np.mean(
        [
            all_predictions[name]
            for name in seed_models
        ],
        axis=0
    )

    error = float(
        np.sqrt(
            np.mean(
                (ensemble - targets) ** 2
            )
        )
    )

    ensemble_results["ensemble_32_seeds"] = error

    ensemble_configs["ensemble_32_seeds"] = {
        "models": seed_models,
        "weights": [1.0 / 3] * 3
    }

    print("\nEnsemble of 32-dimensional seeds:")
    print(seed_models)
    print(f"RMSE: {error:.4f}")

    # --------------------------------------------------------
    # Weighted ensemble of two best individual models
    # --------------------------------------------------------

    first = ranked_models[0]
    second = ranked_models[1]

    best_weighted_rmse = float("inf")
    best_weight = None

    for weight in np.linspace(0, 1, 21):

        ensemble = (
            weight * all_predictions[first]
            + (1 - weight) * all_predictions[second]
        )

        error = float(
            np.sqrt(
                np.mean(
                    (ensemble - targets) ** 2
                )
            )
        )

        if error < best_weighted_rmse:

            best_weighted_rmse = error
            best_weight = float(weight)

    ensemble_results["weighted_top_2"] = (
        best_weighted_rmse
    )

    ensemble_configs["weighted_top_2"] = {
        "models": [first, second],
        "weights": [
            best_weight,
            1 - best_weight
        ]
    }

    print("\nWeighted top 2 ensemble:")

    print(
        f"{first}: "
        f"{best_weight:.2f}"
    )

    print(
        f"{second}: "
        f"{1 - best_weight:.2f}"
    )

    print(f"RMSE: {best_weighted_rmse:.4f}")

    return ensemble_results, ensemble_configs


# ============================================================
# Main
# ============================================================

def main():

    set_seed()

    df, id_to_class = load_data()

    num_classes = len(id_to_class)

    train_df, val_df = split_data(df)

    val_loader = make_loader(
        val_df,
        shuffle=False
    )

    # --------------------------------------------------------
    # Experiment configurations
    # --------------------------------------------------------

    experiments = [

        ("anti_mlp_4", 4, 42),

        ("anti_mlp_8", 8, 42),

        ("anti_mlp_12", 12, 42),

        ("anti_mlp_16", 16, 42),

        ("anti_mlp_24", 24, 42),

        ("anti_mlp_32_seed123", 32, 123),

        ("anti_mlp_32_seed456", 32, 456)

    ]

    results = {}
    all_predictions = {}
    checkpoint_paths = {}

    reference_targets = None

    # --------------------------------------------------------
    # Train new models
    # --------------------------------------------------------

    for name, dim, seed in experiments:

        set_seed(seed)

        train_loader = make_loader(
            train_df,
            shuffle=True
        )

        model = AdvancedMLP(
            num_classes,
            dim,
            antisymmetric=True
        )

        model, error = train_model(

            name,
            model,
            dim,
            seed,
            train_loader,
            val_loader,
            id_to_class

        )

        predictions, targets = get_predictions(
            model,
            val_loader
        )

        if reference_targets is None:

            reference_targets = targets.copy()

        else:

            assert np.array_equal(
                reference_targets,
                targets
            )

        results[name] = error

        all_predictions[name] = predictions

        checkpoint_paths[name] = f"{CHECKPOINT_DIR}/{name}.pth"

        del model

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Load existing 32-dimensional model
    # --------------------------------------------------------

    old_model = load_existing_model(
        id_to_class
    )

    predictions, targets = get_predictions(
        old_model,
        val_loader
    )

    assert np.array_equal(
        reference_targets,
        targets
    )

    old_name = "anti_mlp_32_seed42"

    all_predictions[old_name] = predictions

    results[old_name] = float(
        np.sqrt(
            np.mean(
                (predictions - targets) ** 2
            )
        )
    )

    checkpoint_paths[old_name] = (
        EXISTING_MODEL_PATH
    )

    print(
        f"Existing model RMSE: "
        f"{results[old_name]:.4f}"
    )

    del old_model

    # --------------------------------------------------------
    # Evaluate ensembles
    # --------------------------------------------------------

    ensemble_results, ensemble_configs = (
        evaluate_ensembles(
            results,
            all_predictions,
            reference_targets
        )
    )

    # --------------------------------------------------------
    # Find best overall new configuration
    # --------------------------------------------------------

    current_results = {
        **results,
        **ensemble_results
    }

    best_name = min(
        current_results,
        key=current_results.get
    )

    best_rmse = current_results[best_name]

    if best_name in ensemble_configs:

        best_config = ensemble_configs[best_name]

    else:

        best_config = {
            "models": [best_name],
            "weights": [1.0]
        }

    # --------------------------------------------------------
    # Save best ensemble configuration
    # --------------------------------------------------------

    best_checkpoint_paths = [

        checkpoint_paths[name]

        for name in best_config["models"]

    ]

    torch.save({

        "name": best_name,
        "models": best_config["models"],
        "checkpoint_paths": best_checkpoint_paths,
        "weights": best_config["weights"],
        "val_rmse": float(best_rmse),
        "id_to_class": id_to_class,
        "num_classes": num_classes

    }, f"{CHECKPOINT_DIR}/best_antisymmetric_ensemble.pth")

    # --------------------------------------------------------
    # Compare with previous experiments
    # --------------------------------------------------------

    final_results = {

        **current_results,

        "previous_anti_ensemble": 0.7683,

        "previous_anti_mlp_64": 0.9401,

        "old_embedding_mlp": 1.4923,

        "old_matrix_factorization": 1.9187,

        "old_strength_model": 3.6591

    }

    print("\n" + "=" * 70)
    print("FINAL COMPARISON: SMALL ANTISYMMETRIC MODELS")
    print("=" * 70)

    print(
        f"{'Model':<32}"
        f"{'RMSE':>12}"
        f"{'Score equiv.':>16}"
    )

    print("-" * 70)

    for name, error in sorted(

        final_results.items(),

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

    # --------------------------------------------------------
    # Best configuration summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BEST NEW CONFIGURATION")
    print("=" * 70)

    print("Name:", best_name)
    print(f"RMSE: {best_rmse:.4f}")

    print(
        f"Equivalent score: "
        f"{100 * (1 - best_rmse / BASELINE_RMSE):.2f}"
    )

    print("\nModels and weights:")

    for name, weight in zip(

        best_config["models"],

        best_config["weights"]

    ):

        print(f"  {name}: {weight:.4f}")

    print(
        "\nSaved configuration to "
        f"{CHECKPOINT_DIR}/best_antisymmetric_ensemble.pth"
    )

    if best_rmse < 0.7683:

        improvement = (
            100 * (0.7683 - best_rmse) / 0.7683
        )

        print(
            f"\nImprovement over previous best: "
            f"{improvement:.2f}%"
        )

    else:

        print(
            "\nPrevious antisymmetric ensemble "
            "remains better."
        )


if __name__ == "__main__":

    main()
