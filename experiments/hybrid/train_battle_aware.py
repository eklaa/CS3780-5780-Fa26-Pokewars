
import os
import copy
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from experiments.identity.train_classifier import load_labeled_images

from experiments.identity.train_classifier_v2 import (
    PokemonClassifierV2,
    preprocess_v2,
    build_image_cache,
    augment_batch,
    set_seed
)

from experiments.hybrid.train_regression import split_data

from experiments.hybrid.combined_model_v2 import (
    build_matchup_matrix,
    make_evaluation_split
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRAIN_CSV = "./data/train.csv"

INITIAL_MODEL = "./models/checkpoints/pokemon_classifier_v2.pth"
OUTPUT_MODEL = "./models/checkpoints/pokemon_classifier_battle.pth"

EXTRA_CACHE = "./artifacts/cache/battle_extra_images.npz"

RANDOM_STATE = 42

BATCH_SIZE = 64
EPOCHS = 10
PATIENCE = 4

LEARNING_RATE = 3e-5
WEIGHT_DECAY = 1e-4

TEMPERATURE = 0.75

# Balance classification and battle objectives.
BATTLE_WEIGHT = 0.25

NUM_WORKERS = 0

USE_AMP = DEVICE.type == "cuda"

BASELINE_RMSE = 4.382900214041612

print("Device:", DEVICE)


# ============================================================
# Image storage
# ============================================================

class ImageStore:

    def __init__(
        self,
        labeled,
        required_paths
    ):

        # Reuse the V2 preprocessing cache.

        self.labeled_images = build_image_cache(
            labeled
        )

        labeled_paths = (
            labeled["image"].tolist()
        )

        self.labeled_lookup = {

            path: i

            for i, path in enumerate(
                labeled_paths
            )

        }

        extra_paths = sorted(

            set(required_paths)
            - set(labeled_paths)

        )

        self.extra_lookup = {

            path: i

            for i, path in enumerate(
                extra_paths
            )

        }

        self.extra_images = self.load_extra(
            extra_paths
        )

    def load_extra(self, paths):

        paths = np.asarray(
            paths,
            dtype=str
        )

        if os.path.exists(EXTRA_CACHE):

            with np.load(
                EXTRA_CACHE,
                allow_pickle=False
            ) as cache:

                if np.array_equal(
                    cache["paths"],
                    paths
                ):

                    print(
                        "Loading extra image cache..."
                    )

                    return cache["images"]

        images = np.empty(

            (len(paths), 5, 32, 32),

            dtype=np.uint8

        )

        print(
            "Preprocessing extra images:",
            len(paths)
        )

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

        os.makedirs(os.path.dirname(EXTRA_CACHE), exist_ok=True)

        np.savez(

            EXTRA_CACHE,

            paths=paths,

            images=images

        )

        return images

    def get(self, path):

        if path in self.labeled_lookup:

            image = self.labeled_images[
                self.labeled_lookup[path]
            ]

        else:

            image = self.extra_images[
                self.extra_lookup[path]
            ]

        return torch.from_numpy(image)


# ============================================================
# Datasets
# ============================================================

class IdentityDataset(Dataset):

    def __init__(
        self,
        labeled,
        indices,
        store
    ):

        subset = labeled.iloc[indices]

        self.paths = subset["image"].tolist()

        self.labels = subset["label"].to_numpy(
            dtype=np.int64
        )

        self.store = store

    def __len__(self):

        return len(self.paths)

    def __getitem__(self, index):

        return (

            self.store.get(
                self.paths[index]
            ),

            int(self.labels[index])

        )


class BattleDataset(Dataset):

    def __init__(self, df, store):

        self.first = df[
            "noisy_image1"
        ].tolist()

        self.second = df[
            "noisy_image2"
        ].tolist()

        self.targets = df[
            "result"
        ].to_numpy(dtype=np.float32)

        self.store = store

    def __len__(self):

        return len(self.targets)

    def __getitem__(self, index):

        return (

            self.store.get(
                self.first[index]
            ),

            self.store.get(
                self.second[index]
            ),

            self.targets[index]

        )


def make_loader(dataset, shuffle):

    return DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=shuffle,

        num_workers=NUM_WORKERS,

        pin_memory=USE_AMP

    )


# ============================================================
# Prepare data without image leakage
# ============================================================

def prepare_data():

    labeled, mapping = load_labeled_images()

    indices = np.arange(len(labeled))

    identity_train, identity_val = (
        train_test_split(

            indices,

            test_size=0.15,

            random_state=RANDOM_STATE,

            stratify=labeled["label"]

        )
    )

    identity_val_paths = set(

        labeled.iloc[identity_val]["image"]

    )

    df = pd.read_csv(TRAIN_CSV)

    battle_train, battle_val = split_data(df)

    # Preserve the original classifier validation
    # images. Neither training objective may see
    # these images during fine-tuning.

    allowed = (

        ~battle_train["noisy_image1"].isin(
            identity_val_paths
        )

        &

        ~battle_train["noisy_image2"].isin(
            identity_val_paths
        )

    )

    battle_train = battle_train[
        allowed
    ].reset_index(drop=True)

    # Preserve our previous tuning/evaluation split.
    # Only use tuning rows for checkpoint selection.

    tuning_mask, evaluation_mask = (
        make_evaluation_split(battle_val)
    )

    battle_tuning = battle_val[
        tuning_mask
    ].reset_index(drop=True)

    battle_evaluation = battle_val[
        evaluation_mask
    ].reset_index(drop=True)

    train_paths = (

        set(battle_train["noisy_image1"])

        | set(battle_train["noisy_image2"])

        | set(
            labeled.iloc[identity_train]["image"]
        )

    )

    validation_paths = (

        set(battle_val["noisy_image1"])

        | set(battle_val["noisy_image2"])

        | identity_val_paths

    )

    assert not (
        train_paths & validation_paths
    ), "Image leakage detected."

    required_paths = (
        train_paths | validation_paths
    )

    print("\nDataset sizes")

    print(
        "Identity training:",
        len(identity_train)
    )

    print(
        "Identity validation:",
        len(identity_val)
    )

    print(
        "Battle training:",
        len(battle_train)
    )

    print(
        "Battle tuning:",
        len(battle_tuning)
    )

    print(
        "Battle evaluation:",
        len(battle_evaluation)
    )

    print(

        "Training battles without both IDs:",

        battle_train[
            ["pokemon_id1", "pokemon_id2"]
        ].isna().any(axis=1).sum()

    )

    store = ImageStore(
        labeled,
        required_paths
    )

    identity_train_loader = make_loader(

        IdentityDataset(
            labeled,
            identity_train,
            store
        ),

        shuffle=True

    )

    identity_val_loader = make_loader(

        IdentityDataset(
            labeled,
            identity_val,
            store
        ),

        shuffle=False

    )

    battle_train_loader = make_loader(

        BattleDataset(
            battle_train,
            store
        ),

        shuffle=True

    )

    battle_tuning_loader = make_loader(

        BattleDataset(
            battle_tuning,
            store
        ),

        shuffle=False

    )

    battle_evaluation_loader = make_loader(

        BattleDataset(
            battle_evaluation,
            store
        ),

        shuffle=False

    )

    return (

        mapping,

        identity_train_loader,

        identity_val_loader,

        battle_train_loader,

        battle_tuning_loader,

        battle_evaluation_loader

    )


# ============================================================
# Model and differentiable battle prediction
# ============================================================

def load_model(mapping):

    checkpoint = torch.load(

        INITIAL_MODEL,

        map_location=DEVICE,

        weights_only=False

    )

    assert checkpoint["id_to_class"] == mapping

    model = PokemonClassifierV2(
        len(mapping)
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model


def normalize(images):

    return images.to(

        DEVICE,
        non_blocking=True

    ).float() / 127.5 - 1.0


def battle_prediction(
    logits1,
    logits2,
    matrix
):

    p1 = torch.softmax(

        logits1.float() / TEMPERATURE,

        dim=1

    )

    p2 = torch.softmax(

        logits2.float() / TEMPERATURE,

        dim=1

    )

    # Differentiable expected matchup score.
    # Gradients flow into p1 and p2, and therefore
    # into the classifier's weights.

    return (

        (p1 @ matrix) * p2

    ).sum(dim=1)


# ============================================================
# Training
# ============================================================

def train_epoch(
    model,
    matrix,
    identity_loader,
    battle_loader,
    optimizer,
    scaler
):

    model.train()

    identity_iterator = iter(
        identity_loader
    )

    total_identity_loss = 0.0
    total_battle_error = 0.0

    total_identity = 0
    total_battles = 0

    total_correct = 0

    for step, (
        images1,
        images2,
        targets
    ) in enumerate(battle_loader):

        # Draw a batch of labeled identity images
        # alongside each batch of battles.

        try:

            identity_images, labels = next(
                identity_iterator
            )

        except StopIteration:

            identity_iterator = iter(
                identity_loader
            )

            identity_images, labels = next(
                identity_iterator
            )

        images1 = normalize(images1)
        images2 = normalize(images2)

        identity_images = normalize(
            identity_images
        )

        labels = labels.to(DEVICE)

        targets = targets.to(
            DEVICE
        ).float()

        images1 = augment_batch(images1)
        images2 = augment_batch(images2)

        identity_images = augment_batch(
            identity_images
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------
        # Classification objective
        # ----------------------------------------

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            identity_logits = model(
                identity_images
            )

            identity_loss = F.cross_entropy(

                identity_logits,

                labels,

                label_smoothing=0.05

            )

        # Accumulate classification gradients.

        scaler.scale(
            identity_loss
        ).backward()

        # ----------------------------------------
        # Battle prediction objective
        # ----------------------------------------

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            logits1 = model(images1)
            logits2 = model(images2)

        predictions = battle_prediction(

            logits1,

            logits2,

            matrix

        )

        battle_loss = F.mse_loss(

            predictions,

            targets

        )

        # Accumulate battle prediction gradients.

        scaler.scale(

            BATTLE_WEIGHT * battle_loss

        ).backward()

        # Both objectives now contribute to
        # the same optimizer update.

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0

        )

        scaler.step(optimizer)
        scaler.update()

        total_identity_loss += (

            identity_loss.item()
            * len(labels)

        )

        total_battle_error += (

            battle_loss.item()
            * len(targets)

        )

        total_correct += (

            identity_logits.argmax(dim=1)
            == labels

        ).sum().item()

        total_identity += len(labels)

        total_battles += len(targets)

        if (step + 1) % 500 == 0:

            print(

                f"  Step {step + 1}/"
                f"{len(battle_loader)} | "

                f"Battle RMSE: "
                f"{np.sqrt(total_battle_error / total_battles):.4f}"

            )

    return (

        total_identity_loss / total_identity,

        total_correct / total_identity,

        np.sqrt(
            total_battle_error / total_battles
        )

    )


# ============================================================
# Validation
# ============================================================

@torch.inference_mode()
def evaluate_identity(model, loader):

    model.eval()

    total_correct = 0
    total_top5 = 0
    total_loss = 0.0
    total = 0

    for images, labels in loader:

        images = normalize(images)

        labels = labels.to(DEVICE)

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            logits = model(images)

        logits = logits.float()

        total_loss += F.cross_entropy(

            logits,

            labels,

            reduction="sum"

        ).item()

        total_correct += (

            logits.argmax(dim=1) == labels

        ).sum().item()

        top5 = logits.topk(
            5, dim=1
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


@torch.inference_mode()
def evaluate_battle(model, matrix, loader):

    model.eval()

    squared_error = 0.0
    total = 0

    for images1, images2, targets in loader:

        images1 = normalize(images1)
        images2 = normalize(images2)

        targets = targets.to(
            DEVICE
        ).float()

        with torch.autocast(

            device_type=DEVICE.type,

            enabled=USE_AMP

        ):

            logits1 = model(images1)
            logits2 = model(images2)

        predictions = battle_prediction(

            logits1,

            logits2,

            matrix

        )

        squared_error += (

            (predictions - targets) ** 2

        ).sum().item()

        total += len(targets)

    return float(
        np.sqrt(squared_error / total)
    )


def equivalent_score(error):

    return 100 * (

        1 - error / BASELINE_RMSE

    )


# ============================================================
# Main
# ============================================================

def main():

    set_seed(RANDOM_STATE)

    (

        mapping,

        identity_train_loader,

        identity_val_loader,

        battle_train_loader,

        battle_tuning_loader,

        battle_evaluation_loader

    ) = prepare_data()

    model = load_model(mapping)

    # Build the existing matchup ensemble.
    # We do NOT update it during fine-tuning.

    matrix = build_matchup_matrix(
        mapping
    ).detach()

    matrix = matrix.detach().clone()

    matrix.requires_grad_(False)

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = (

        torch.optim.lr_scheduler
        .ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=2

        )

    )

    scaler = torch.amp.GradScaler(

        DEVICE.type,

        enabled=USE_AMP

    )

    # ========================================================
    # Evaluate original classifier before fine-tuning
    # ========================================================

    print("\nEvaluating starting model...")

    initial_loss, initial_acc, initial_top5 = (

        evaluate_identity(

            model,

            identity_val_loader

        )

    )

    initial_tuning_rmse = evaluate_battle(

        model,

        matrix,

        battle_tuning_loader

    )

    print("\n" + "=" * 65)
    print("BEFORE FINE-TUNING")
    print("=" * 65)

    print(
        f"Identity accuracy: "
        f"{initial_acc:.2%}"
    )

    print(
        f"Identity top5: "
        f"{initial_top5:.2%}"
    )

    print(
        f"Battle tuning RMSE: "
        f"{initial_tuning_rmse:.4f}"
    )

    initial_weights = copy.deepcopy(
        model.state_dict()
    )

    best_weights = initial_weights

    best_rmse = initial_tuning_rmse

    best_epoch = 0

    epochs_without_improvement = 0

    # ========================================================
    # Fine-tuning
    # ========================================================

    for epoch in range(EPOCHS):

        (

            train_identity_loss,

            train_identity_acc,

            train_battle_rmse

        ) = train_epoch(

            model,

            matrix,

            identity_train_loader,

            battle_train_loader,

            optimizer,

            scaler

        )

        val_loss, val_acc, val_top5 = (

            evaluate_identity(

                model,

                identity_val_loader

            )

        )

        tuning_rmse = evaluate_battle(

            model,

            matrix,

            battle_tuning_loader

        )

        improved = tuning_rmse < best_rmse

        if improved:

            best_rmse = tuning_rmse

            best_epoch = epoch + 1

            best_weights = copy.deepcopy(

                model.state_dict()

            )

            epochs_without_improvement = 0

            torch.save({

                "model_state_dict": best_weights,

                "id_to_class": mapping,

                "num_classes": len(mapping),

                "val_loss": float(val_loss),

                "val_accuracy": float(val_acc),

                "val_top5": float(val_top5),

                "battle_tuning_rmse": best_rmse,

                "epoch": best_epoch,

                "input_channels": 5,

                "architecture": "residual_v2",

                "battle_weight": BATTLE_WEIGHT,

                "temperature": TEMPERATURE

            }, OUTPUT_MODEL)

        else:

            epochs_without_improvement += 1

        print(

            f"\nEpoch {epoch + 1}/{EPOCHS} | "

            f"Train CE: "
            f"{train_identity_loss:.4f} | "

            f"Train Acc: "
            f"{train_identity_acc:.2%} | "

            f"Train Battle RMSE: "
            f"{train_battle_rmse:.4f}"

        )

        print(

            f"Val Acc: {val_acc:.2%} | "

            f"Val Top5: {val_top5:.2%} | "

            f"Tuning RMSE: {tuning_rmse:.4f}"

            + (" *" if improved else "")

        )

        scheduler.step(tuning_rmse)

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping.")

            break

    # ========================================================
    # Final comparison
    # ========================================================

    # Evaluation rows are not used for checkpoint
    # selection during this training run.

    model.load_state_dict(initial_weights)

    initial_eval_rmse = evaluate_battle(

        model,

        matrix,

        battle_evaluation_loader

    )

    model.load_state_dict(best_weights)

    final_loss, final_acc, final_top5 = (

        evaluate_identity(

            model,

            identity_val_loader

        )

    )

    final_eval_rmse = evaluate_battle(

        model,

        matrix,

        battle_evaluation_loader

    )

    print("\n" + "=" * 70)
    print("BATTLE-AWARE FINE-TUNING RESULTS")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(

        f"Original identity accuracy: "
        f"{initial_acc:.2%}"

    )

    print(

        f"Fine-tuned identity accuracy: "
        f"{final_acc:.2%}"

    )

    print(

        f"Original identity top5: "
        f"{initial_top5:.2%}"

    )

    print(

        f"Fine-tuned identity top5: "
        f"{final_top5:.2%}"

    )

    print(

        f"Original tuning RMSE: "
        f"{initial_tuning_rmse:.4f}"

    )

    print(

        f"Fine-tuned tuning RMSE: "
        f"{best_rmse:.4f}"

    )

    print(

        f"Original evaluation RMSE: "
        f"{initial_eval_rmse:.4f}"

    )

    print(

        f"Fine-tuned evaluation RMSE: "
        f"{final_eval_rmse:.4f}"

    )

    print(

        f"Original equivalent score: "
        f"{equivalent_score(initial_eval_rmse):.2f}"

    )

    print(

        f"Fine-tuned equivalent score: "
        f"{equivalent_score(final_eval_rmse):.2f}"

    )

    if best_epoch == 0:

        print(

            "\nNo fine-tuned checkpoint improved "
            "the original tuning RMSE."

        )

        print(
            "Keep using the original classifier."
        )

    else:

        print(
            "\nSaved:", OUTPUT_MODEL
        )


if __name__ == "__main__":

    main()
