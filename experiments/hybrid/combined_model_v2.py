
import os
import hashlib
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from experiments.identity.train_classifier import (
    PokemonClassifier,
    preprocess
)

from experiments.identity.train_classifier_v2 import (
    PokemonClassifierV2,
    preprocess_v2
)

from experiments.matchup.train_small_ids import AdvancedMLP
from experiments.hybrid.train_regression import split_data


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = ""

TRAIN_CSV = "./data/train.csv"
TEST_CSV = "./data/test.csv"
SAMPLE_SUBMISSION = "./data/sample_submission.csv"

V1_PATH = "./models/checkpoints/pokemon_classifier.pth"
V2_PATH = "./models/checkpoints/pokemon_classifier_v2.pth"

ENSEMBLE_PATH = "./models/checkpoints/best_antisymmetric_ensemble.pth"

SUBMISSION_PATH = "./submissions/submission_combined_v2.csv"

CACHE_DIR = "./artifacts/cache/combined_v2"

IMAGE_BATCH_SIZE = 256
MATRIX_BATCH_SIZE = 8192
PRED_BATCH_SIZE = 1024

BASELINE_RMSE = 4.382900214041612

TEMPERATURES = [
    0.5, 0.75, 1.0, 1.25,
    1.5, 1.75, 2.0
]

TTA_ANGLES = [0, -20, -10, 10, 20]

V1_WEIGHTS = [0.0, 0.1, 0.2, 0.3]

USE_AMP = DEVICE.type == "cuda"

os.makedirs(CACHE_DIR, exist_ok=True)

print("Device:", DEVICE)


# ============================================================
# Utility functions
# ============================================================

def rmse(predictions, targets):

    return float(
        np.sqrt(
            np.mean(
                (predictions - targets) ** 2
            )
        )
    )


def equivalent_score(error):

    return 100 * (
        1 - error / BASELINE_RMSE
    )


def load_checkpoint(path):

    # Only load our own trusted checkpoints.

    return torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )


# ============================================================
# Load classifiers
# ============================================================

def load_classifiers():

    checkpoint_v1 = load_checkpoint(V1_PATH)
    checkpoint_v2 = load_checkpoint(V2_PATH)

    mapping = checkpoint_v2["id_to_class"]

    assert checkpoint_v1["id_to_class"] == mapping

    num_classes = len(mapping)

    model_v1 = PokemonClassifier(
        num_classes
    ).to(DEVICE)

    model_v1.load_state_dict(
        checkpoint_v1["model_state_dict"]
    )

    model_v1.eval()

    model_v2 = PokemonClassifierV2(
        num_classes
    ).to(DEVICE)

    model_v2.load_state_dict(
        checkpoint_v2["model_state_dict"]
    )

    model_v2.eval()

    print("\nLoaded classifier V1.")
    print(
        "Validation accuracy:",
        checkpoint_v1["val_accuracy"]
    )

    print("\nLoaded classifier V2.")
    print(
        "Validation accuracy:",
        checkpoint_v2["val_accuracy"]
    )

    return model_v1, model_v2, mapping


# ============================================================
# Build antisymmetric matchup matrix
# ============================================================

@torch.inference_mode()
def build_matchup_matrix(classifier_mapping):

    config = load_checkpoint(ENSEMBLE_PATH)

    print("\nLoading matchup ensemble...")
    print("Ensemble RMSE:", config["val_rmse"])

    num_classes = len(classifier_mapping)

    classifier_ids = sorted(
        classifier_mapping,
        key=classifier_mapping.get
    )

    matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.float32,
        device=DEVICE
    )

    assert np.isclose(
        sum(config["weights"]),
        1.0
    )

    for path, weight in zip(
        config["checkpoint_paths"],
        config["weights"]
    ):

        if weight == 0:
            continue

        checkpoint = load_checkpoint(path)

        matchup_mapping = checkpoint["id_to_class"]

        assert set(matchup_mapping) == set(
            classifier_mapping
        )

        model = AdvancedMLP(
            num_classes,
            checkpoint["embedding_dim"],
            antisymmetric=True
        ).to(DEVICE)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        remap = torch.tensor(

            [
                matchup_mapping[pid]
                for pid in classifier_ids
            ],

            dtype=torch.long,
            device=DEVICE

        )

        predictions = torch.empty(
            num_classes * num_classes,
            dtype=torch.float32,
            device=DEVICE
        )

        for start in range(
            0,
            len(predictions),
            MATRIX_BATCH_SIZE
        ):

            end = min(
                start + MATRIX_BATCH_SIZE,
                len(predictions)
            )

            flat_indices = torch.arange(
                start,
                end,
                device=DEVICE
            )

            first = remap[
                flat_indices // num_classes
            ]

            second = remap[
                flat_indices % num_classes
            ]

            predictions[start:end] = model(
                first,
                second
            ).clamp(0, 10)

        matrix += weight * predictions.reshape(
            num_classes,
            num_classes
        )

        print(
            f"Loaded {path} | "
            f"Weight: {weight:.4f}"
        )

        del model, predictions

    reversal_error = (
        matrix + matrix.T - 10
    ).abs().max().item()

    print(
        "Maximum antisymmetry error:",
        reversal_error
    )

    print("Matchup matrix:", matrix.shape)

    return matrix


# ============================================================
# Image rotation for TTA
# ============================================================

def rotate_batch(images, angle):

    if angle == 0:
        return images

    rad = np.deg2rad(angle)

    theta = torch.tensor(

        [
            [np.cos(rad), -np.sin(rad), 0],
            [np.sin(rad), np.cos(rad), 0]
        ],

        dtype=images.dtype,
        device=images.device

    ).unsqueeze(0).repeat(
        len(images), 1, 1
    )

    grid = F.affine_grid(
        theta,
        images.shape,
        align_corners=False
    )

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

    return F.grid_sample(

        images - background,

        grid,

        mode="bilinear",

        padding_mode="zeros",

        align_corners=False

    ) + background


# ============================================================
# Cache utilities
# ============================================================

def cache_signature(paths, checkpoint_path, mode):

    digest = hashlib.sha256()

    for path in paths:

        digest.update(
            str(path).encode("utf-8")
        )

        digest.update(b"\0")

    # Include checkpoint contents so retraining
    # automatically invalidates old caches.

    with open(checkpoint_path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    digest.update(mode.encode("utf-8"))

    digest.update(
        str(TTA_ANGLES).encode("utf-8")
    )

    return digest.hexdigest()[:20]


# ============================================================
# Extract classifier outputs
# ============================================================

@torch.inference_mode()
def extract_outputs(
    model,
    paths,
    num_classes,
    version,
    use_tta=False
):

    checkpoint_path = (
        V1_PATH if version == 1 else V2_PATH
    )

    mode = f"v{version}_tta{use_tta}_preprocess1"

    signature = cache_signature(
        paths,
        checkpoint_path,
        mode
    )

    cache_path = os.path.join(
        CACHE_DIR,
        f"{mode}_{signature}.npy"
    )

    expected_shape = (
        len(paths),
        num_classes
    )

    if os.path.exists(cache_path):

        cached = np.load(
            cache_path,
            mmap_mode="r"
        )

        if cached.shape == expected_shape:

            print("\nLoading cache:", cache_path)

            return cached

    print(
        f"\nClassifying {len(paths)} images | "
        f"V{version} | TTA={use_tta}"
    )

    temp_path = cache_path + ".tmp"

    outputs = np.lib.format.open_memmap(

        temp_path,

        mode="w+",

        dtype=np.float16,

        shape=expected_shape

    )

    for start in range(
        0,
        len(paths),
        IMAGE_BATCH_SIZE
    ):

        end = min(
            start + IMAGE_BATCH_SIZE,
            len(paths)
        )

        batch = []

        for path in paths[start:end]:

            if version == 1:

                image = preprocess(
                    os.path.join(DATA_DIR, path)
                )

            else:

                image = preprocess_v2(path)

            batch.append(image)

        images = torch.from_numpy(
            np.stack(batch)
        ).to(DEVICE).float() / 127.5 - 1.0

        if use_tta:

            probabilities = torch.zeros(

                len(images),
                num_classes,

                device=DEVICE,

                dtype=torch.float32

            )

            for angle in TTA_ANGLES:

                transformed = rotate_batch(
                    images,
                    angle
                )

                with torch.autocast(

                    device_type=DEVICE.type,

                    enabled=USE_AMP

                ):

                    logits = model(transformed)

                probabilities += torch.softmax(
                    logits.float(),
                    dim=1
                )

            probabilities /= len(TTA_ANGLES)

            # Store log probabilities so temperature
            # calibration can be applied afterward.

            result = probabilities.clamp_min(
                1e-12
            ).log()

        else:

            with torch.autocast(

                device_type=DEVICE.type,

                enabled=USE_AMP

            ):

                result = model(images).float()

        outputs[start:end] = (
            result.cpu().numpy().astype(np.float16)
        )

        if (
            start % (IMAGE_BATCH_SIZE * 50) == 0
            or end == len(paths)
        ):

            print(
                f"Classified {end}/{len(paths)}"
            )

    outputs.flush()

    del outputs

    os.replace(temp_path, cache_path)

    print("Saved cache:", cache_path)

    return np.load(
        cache_path,
        mmap_mode="r"
    )


# ============================================================
# Prepare battle rows
# ============================================================

def prepare_rows(df):

    paths = sorted(

        set(df["noisy_image1"])
        | set(df["noisy_image2"])

    )

    path_to_index = {

        path: i

        for i, path in enumerate(paths)

    }

    idx1 = df["noisy_image1"].map(
        path_to_index
    ).to_numpy(dtype=np.int64)

    idx2 = df["noisy_image2"].map(
        path_to_index
    ).to_numpy(dtype=np.int64)

    return paths, idx1, idx2


# ============================================================
# Calibrated battle prediction
# ============================================================

def get_probabilities(outputs, indices, temperature):

    batch = np.asarray(
        outputs[indices],
        dtype=np.float32
    )

    logits = torch.from_numpy(batch).to(DEVICE)

    return torch.softmax(
        logits / temperature,
        dim=1
    )


@torch.inference_mode()
def predict_battles(
    outputs_v2,
    idx1,
    idx2,
    matrix,
    temperature,
    outputs_v1=None,
    v1_weight=0.0,
    v1_temperature=1.5
):

    predictions = np.empty(
        len(idx1),
        dtype=np.float32
    )

    for start in range(
        0,
        len(idx1),
        PRED_BATCH_SIZE
    ):

        end = min(
            start + PRED_BATCH_SIZE,
            len(idx1)
        )

        first = idx1[start:end]
        second = idx2[start:end]

        p1 = get_probabilities(
            outputs_v2,
            first,
            temperature
        )

        p2 = get_probabilities(
            outputs_v2,
            second,
            temperature
        )

        if v1_weight > 0:

            old_p1 = get_probabilities(
                outputs_v1,
                first,
                v1_temperature
            )

            old_p2 = get_probabilities(
                outputs_v1,
                second,
                v1_temperature
            )

            p1 = (
                (1 - v1_weight) * p1
                + v1_weight * old_p1
            )

            p2 = (
                (1 - v1_weight) * p2
                + v1_weight * old_p2
            )

        scores = (
            (p1 @ matrix) * p2
        ).sum(dim=1)

        predictions[start:end] = (
            scores.cpu().numpy()
        )

    return np.clip(predictions, 0, 10)


# ============================================================
# Separate tuning and evaluation rows
# ============================================================

def make_evaluation_split(val_df):

    paths = sorted(

        set(val_df["noisy_image1"])
        | set(val_df["noisy_image2"])

    )

    rng = np.random.default_rng(42)

    rng.shuffle(paths)

    tuning_paths = set(
        paths[:len(paths) // 2]
    )

    first = val_df["noisy_image1"].isin(
        tuning_paths
    ).to_numpy()

    second = val_df["noisy_image2"].isin(
        tuning_paths
    ).to_numpy()

    tuning_mask = first & second

    evaluation_mask = ~first & ~second

    print("\nTuning rows:", tuning_mask.sum())

    print(
        "Evaluation rows:",
        evaluation_mask.sum()
    )

    return tuning_mask, evaluation_mask


# ============================================================
# Validation experiments
# ============================================================

def run_experiments(
    model_v1,
    model_v2,
    matrix,
    num_classes
):

    train_df = pd.read_csv(TRAIN_CSV)

    _, val_df = split_data(train_df)

    assert val_df["pokemon_id1"].isna().all()
    assert val_df["pokemon_id2"].isna().all()

    paths, idx1, idx2 = prepare_rows(val_df)

    targets = val_df["result"].to_numpy(
        dtype=np.float32
    )

    tuning_mask, evaluation_mask = (
        make_evaluation_split(val_df)
    )

    outputs_v1 = extract_outputs(

        model_v1,
        paths,
        num_classes,
        version=1

    )

    outputs_v2 = extract_outputs(

        model_v2,
        paths,
        num_classes,
        version=2,
        use_tta=False

    )

    outputs_tta = extract_outputs(

        model_v2,
        paths,
        num_classes,
        version=2,
        use_tta=True

    )

    experiments = []

    best_config = None

    best_tuning_rmse = float("inf")

    print("\n" + "=" * 70)
    print("CALIBRATION EXPERIMENTS")
    print("=" * 70)

    # Select configurations using tuning rows only.

    for use_tta, outputs in [

        (False, outputs_v2),
        (True, outputs_tta)

    ]:

        for temperature in TEMPERATURES:

            for v1_weight in V1_WEIGHTS:

                predictions = predict_battles(

                    outputs,

                    idx1[tuning_mask],

                    idx2[tuning_mask],

                    matrix,

                    temperature,

                    outputs_v1,

                    v1_weight

                )

                error = rmse(

                    predictions,

                    targets[tuning_mask]

                )

                config = {

                    "tta": use_tta,

                    "temperature": temperature,

                    "v1_weight": v1_weight,

                    "tuning_rmse": error

                }

                experiments.append(config)

                print(

                    f"TTA={str(use_tta):5s} | "

                    f"T={temperature:.2f} | "

                    f"V1={v1_weight:.2f} | "

                    f"Tuning RMSE={error:.4f}"

                )

                if error < best_tuning_rmse:

                    best_tuning_rmse = error

                    best_config = config.copy()

    # Compare V2 alone, TTA, and classifier ensembles
    # using their best tuning configurations.

    print("\n" + "=" * 70)
    print("BEST CONFIGURATIONS BY CATEGORY")
    print("=" * 70)

    categories = {

        "V2 alone": [

            c for c in experiments

            if not c["tta"]
            and c["v1_weight"] == 0

        ],

        "V2 + TTA": [

            c for c in experiments

            if c["tta"]
            and c["v1_weight"] == 0

        ],

        "V1 + V2 ensemble": [

            c for c in experiments

            if c["v1_weight"] > 0

        ]

    }

    for name, configs in categories.items():

        best = min(
            configs,
            key=lambda c: c["tuning_rmse"]
        )

        print(
            f"{name:<22} | "
            f"Tuning RMSE: {best['tuning_rmse']:.4f} | "
            f"TTA: {best['tta']} | "
            f"T: {best['temperature']} | "
            f"V1 weight: {best['v1_weight']}"
        )

    # Evaluate the selected configuration.

    selected_outputs = (

        outputs_tta

        if best_config["tta"]

        else outputs_v2

    )

    predictions = predict_battles(

        selected_outputs,

        idx1,

        idx2,

        matrix,

        best_config["temperature"],

        outputs_v1,

        best_config["v1_weight"]

    )

    evaluation_rmse = rmse(

        predictions[evaluation_mask],

        targets[evaluation_mask]

    )

    full_rmse = rmse(
        predictions,
        targets
    )

    baseline = rmse(

        np.full(
            evaluation_mask.sum(),
            5.0
        ),

        targets[evaluation_mask]

    )

    print("\n" + "=" * 70)
    print("BEST COMBINED MODEL V2")
    print("=" * 70)

    print("TTA:", best_config["tta"])

    print(
        "Temperature:",
        best_config["temperature"]
    )

    print(
        "V1 weight:",
        best_config["v1_weight"]
    )

    print(
        "V2 weight:",
        1 - best_config["v1_weight"]
    )

    print(
        f"Tuning RMSE: "
        f"{best_tuning_rmse:.4f}"
    )

    print(
        f"Evaluation RMSE: "
        f"{evaluation_rmse:.4f}"
    )

    print(
        f"Evaluation baseline: "
        f"{baseline:.4f}"
    )

    print(
        f"Estimated score: "
        f"{equivalent_score(evaluation_rmse):.2f}"
    )

    print(
        f"Full validation RMSE: "
        f"{full_rmse:.4f}"
    )

    print(
        "Previous evaluation RMSE: 3.1646"
    )

    print(
        "Target RMSE: 0.8128"
    )

    best_config["evaluation_rmse"] = (
        evaluation_rmse
    )

    best_config["full_rmse"] = full_rmse

    torch.save(
        best_config,
        "./models/checkpoints/best_combined_v2_config.pth"
    )

    pd.DataFrame(experiments).to_csv(

        "./submissions/combined_v2_experiments.csv",

        index=False

    )

    return best_config


# ============================================================
# Generate submission
# ============================================================

def generate_submission(
    model_v1,
    model_v2,
    matrix,
    num_classes,
    config
):

    test_df = pd.read_csv(TEST_CSV)

    sample = pd.read_csv(SAMPLE_SUBMISSION)

    assert len(test_df) == len(sample)

    assert sample["row_id"].is_unique

    paths, idx1, idx2 = prepare_rows(test_df)

    outputs_v2 = extract_outputs(

        model_v2,

        paths,

        num_classes,

        version=2,

        use_tta=config["tta"]

    )

    outputs_v1 = None

    if config["v1_weight"] > 0:

        outputs_v1 = extract_outputs(

            model_v1,

            paths,

            num_classes,

            version=1

        )

    predictions = predict_battles(

        outputs_v2,

        idx1,

        idx2,

        matrix,

        config["temperature"],

        outputs_v1,

        config["v1_weight"]

    )

    assert len(predictions) == len(sample)

    assert np.isfinite(predictions).all()

    assert (
        (predictions >= 0)
        & (predictions <= 10)
    ).all()

    # The test CSV has no row_id column.
    # Use the sample submission's row order,
    # as in our previous successful submission.

    sample["result"] = predictions

    submission = sample[
        ["row_id", "result"]
    ]

    submission.to_csv(

        SUBMISSION_PATH,

        index=False

    )

    print("\n" + "=" * 70)
    print("SUBMISSION GENERATED")
    print("=" * 70)

    print("Saved:", SUBMISSION_PATH)

    print("Rows:", len(submission))

    print("\nPrediction statistics:")

    print(
        submission["result"].describe()
    )

    print("\nFirst five rows:")

    print(submission.head())


# ============================================================
# Main
# ============================================================

def main():

    model_v1, model_v2, mapping = (
        load_classifiers()
    )

    num_classes = len(mapping)

    matrix = build_matchup_matrix(mapping)

    config_path = (
        "./models/checkpoints/best_combined_v2_config.pth"
    )

    config = None

    if os.path.exists(config_path):

        answer = input(

            "\nReuse saved calibration? (y/n): "

        ).strip().lower()

        if answer == "y":

            config = load_checkpoint(
                config_path
            )

            print(
                "Loaded configuration:",
                config
            )

    if config is None:

        config = run_experiments(

            model_v1,

            model_v2,

            matrix,

            num_classes

        )

    answer = input(

        "\nGenerate test submission? (y/n): "

    ).strip().lower()

    if answer == "y":

        generate_submission(

            model_v1,

            model_v2,

            matrix,

            num_classes,

            config

        )


if __name__ == "__main__":

    main()
