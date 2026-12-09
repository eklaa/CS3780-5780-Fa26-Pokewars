
import os
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from experiments.identity.train_classifier import (
    PokemonClassifier,
    preprocess
)

from experiments.hybrid.train_regression import split_data

from experiments.matchup.train_id_models import (
    EmbeddingMLP,
    MatrixFactorization
)


# ============================================================
# Configuration
# ============================================================

DATA_DIR = ""

TRAIN_CSV = "./data/train.csv"
TEST_CSV = "./data/test.csv"
SAMPLE_SUBMISSION = "./data/sample_submission.csv"

CLASSIFIER_PATH = "./models/checkpoints/pokemon_classifier.pth"
MLP_PATH = "./models/checkpoints/embedding_mlp.pth"
MF_PATH = "./models/checkpoints/matrix_factorization.pth"

SUBMISSION_PATH = "./submissions/submission_combined.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_BATCH_SIZE = 256
MATRIX_BATCH_SIZE = 8192
PREDICTION_BATCH_SIZE = 1024

BASELINE_RMSE = 4.382900214041612

RANDOM_STATE = 42

TEMPERATURES = [
    0.5, 0.75, 1.0, 1.25,
    1.5, 1.75, 2.0, 2.5, 3.0
]

MLP_WEIGHTS = [
    0.0, 0.25, 0.5, 0.75, 1.0
]

print("Device:", DEVICE)


# ============================================================
# Load classifier
# ============================================================

def load_classifier():

    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE
    )

    model = PokemonClassifier(
        checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded classifier")
    print(
        "Validation accuracy:",
        checkpoint["val_accuracy"]
    )

    return model, checkpoint["id_to_class"]


# ============================================================
# Load ID-based models
# ============================================================

def load_id_model(path, model_class):

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    model = model_class(
        checkpoint["num_classes"],
        checkpoint["embedding_dim"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Loaded {checkpoint['model_name']} | "
        f"True-ID RMSE: {checkpoint['val_rmse']:.4f}"
    )

    return model, checkpoint["id_to_class"]


# ============================================================
# Build full matchup matrix
# ============================================================

@torch.inference_mode()
def build_matchup_matrix(
    model,
    classifier_mapping,
    matchup_mapping
):

    n = len(classifier_mapping)

    # Match class ordering between checkpoints
    classifier_ids = sorted(
        classifier_mapping,
        key=classifier_mapping.get
    )

    if set(classifier_mapping) != set(matchup_mapping):
        raise ValueError(
            "Classifier and matchup IDs differ"
        )

    index_map = torch.tensor(
        [
            matchup_mapping[pid]
            for pid in classifier_ids
        ],
        dtype=torch.long,
        device=DEVICE
    )

    matrix = torch.empty(
        (n, n),
        dtype=torch.float32,
        device=DEVICE
    )

    flat = matrix.view(-1)

    for start in range(
        0, n * n, MATRIX_BATCH_SIZE
    ):

        end = min(
            start + MATRIX_BATCH_SIZE,
            n * n
        )

        indices = torch.arange(
            start, end, device=DEVICE
        )

        row = indices // n
        col = indices % n

        id1 = index_map[row]
        id2 = index_map[col]

        scores = model(id1, id2)

        flat[start:end] = scores.clamp(0, 10)

    print(
        "Matchup matrix shape:",
        tuple(matrix.shape)
    )

    return matrix


# ============================================================
# Extract classifier logits
# ============================================================

@torch.inference_mode()
def extract_logits(classifier, paths, num_classes):

    logits = torch.empty(
        (len(paths), num_classes),
        dtype=torch.float32
    )

    print("\nClassifying images...")

    for start in range(
        0, len(paths), IMAGE_BATCH_SIZE
    ):

        end = min(
            start + IMAGE_BATCH_SIZE,
            len(paths)
        )

        images = []

        for path in paths[start:end]:

            img = preprocess(
                os.path.join(DATA_DIR, path)
            )

            images.append(img)

        images = torch.from_numpy(
            np.stack(images)
        ).to(DEVICE)

        images = images.float() / 127.5 - 1.0

        outputs = classifier(images)

        logits[start:end] = outputs.cpu()

        if (
            (start // IMAGE_BATCH_SIZE) % 50 == 0
            or end == len(paths)
        ):
            print(
                f"Classified {end}/{len(paths)}"
            )

    return logits


# ============================================================
# Prepare battle image indices
# ============================================================

def prepare_data(df, classifier, num_classes):

    paths = sorted(
        set(df["noisy_image1"]) |
        set(df["noisy_image2"])
    )

    path_to_index = {
        path: i
        for i, path in enumerate(paths)
    }

    idx1 = torch.tensor(
        df["noisy_image1"].map(
            path_to_index
        ).values,
        dtype=torch.long
    )

    idx2 = torch.tensor(
        df["noisy_image2"].map(
            path_to_index
        ).values,
        dtype=torch.long
    )

    logits = extract_logits(
        classifier,
        paths,
        num_classes
    )

    return logits, idx1, idx2


# ============================================================
# Hard prediction
# ============================================================

@torch.inference_mode()
def predict_hard(logits, idx1, idx2, matrix):

    predicted_ids = logits.argmax(dim=1)

    id1 = predicted_ids[idx1].to(DEVICE)
    id2 = predicted_ids[idx2].to(DEVICE)

    predictions = matrix[id1, id2]

    return predictions.cpu().numpy()


# ============================================================
# Soft prediction
# ============================================================

@torch.inference_mode()
def predict_soft(
    logits,
    idx1,
    idx2,
    matrix,
    temperature=1.0
):

    predictions = []

    for start in range(
        0, len(idx1), PREDICTION_BATCH_SIZE
    ):

        end = min(
            start + PREDICTION_BATCH_SIZE,
            len(idx1)
        )

        l1 = logits[
            idx1[start:end]
        ].to(DEVICE)

        l2 = logits[
            idx2[start:end]
        ].to(DEVICE)

        p1 = F.softmax(
            l1 / temperature,
            dim=1
        )

        p2 = F.softmax(
            l2 / temperature,
            dim=1
        )

        # Calculate p1^T M p2
        scores = (
            (p1 @ matrix) * p2
        ).sum(dim=1)

        predictions.append(scores.cpu())

    return torch.cat(
        predictions
    ).numpy()


# ============================================================
# Metrics
# ============================================================

def rmse(predictions, targets):

    return np.sqrt(
        np.mean(
            (predictions - targets) ** 2
        )
    )


def kaggle_score(error):

    return 100 * (
        1 - error / BASELINE_RMSE
    )


# ============================================================
# Split validation into tuning and evaluation
# ============================================================

def make_evaluation_split(val_df):

    paths = sorted(
        set(val_df["noisy_image1"]) |
        set(val_df["noisy_image2"])
    )

    rng = np.random.default_rng(RANDOM_STATE)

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

    tuning = np.flatnonzero(first & second)

    evaluation = np.flatnonzero(
        ~first & ~second
    )

    print("\nTuning rows:", len(tuning))
    print("Evaluation rows:", len(evaluation))

    if not len(tuning) or not len(evaluation):
        raise ValueError("Empty evaluation split")

    return tuning, evaluation


# ============================================================
# Evaluate and tune combined models
# ============================================================

def run_experiments(
    logits,
    idx1,
    idx2,
    targets,
    mlp_matrix,
    mf_matrix,
    tuning_idx,
    evaluation_idx
):

    print("\n" + "=" * 65)
    print("HARD CLASSIFICATION RESULTS")
    print("=" * 65)

    hard_mlp = predict_hard(
        logits, idx1, idx2, mlp_matrix
    )

    hard_mf = predict_hard(
        logits, idx1, idx2, mf_matrix
    )

    for name, preds in [
        ("Hard MLP", hard_mlp),
        ("Hard MF", hard_mf)
    ]:

        error = rmse(
            preds[evaluation_idx],
            targets[evaluation_idx]
        )

        print(
            f"{name:<15} "
            f"RMSE: {error:.4f} | "
            f"Score: {kaggle_score(error):.2f}"
        )

    print("\n" + "=" * 65)
    print("TEMPERATURE AND ENSEMBLE TUNING")
    print("=" * 65)

    best_rmse = float("inf")
    best_config = None
    best_predictions = None

    for temperature in TEMPERATURES:

        mlp_preds = predict_soft(
            logits,
            idx1,
            idx2,
            mlp_matrix,
            temperature
        )

        mf_preds = predict_soft(
            logits,
            idx1,
            idx2,
            mf_matrix,
            temperature
        )

        mlp_error = rmse(
            mlp_preds[tuning_idx],
            targets[tuning_idx]
        )

        mf_error = rmse(
            mf_preds[tuning_idx],
            targets[tuning_idx]
        )

        print(
            f"T={temperature:<5} | "
            f"MLP RMSE: {mlp_error:.4f} | "
            f"MF RMSE: {mf_error:.4f}"
        )

        for weight in MLP_WEIGHTS:

            combined = (
                weight * mlp_preds
                + (1 - weight) * mf_preds
            )

            error = rmse(
                combined[tuning_idx],
                targets[tuning_idx]
            )

            if error < best_rmse:

                best_rmse = error

                best_config = {
                    "temperature": temperature,
                    "mlp_weight": weight
                }

                best_predictions = combined.copy()

    final_rmse = rmse(
        best_predictions[evaluation_idx],
        targets[evaluation_idx]
    )

    baseline = rmse(
        np.full(len(evaluation_idx), 5.0),
        targets[evaluation_idx]
    )

    print("\n" + "=" * 65)
    print("BEST COMBINED MODEL")
    print("=" * 65)

    print(
        "Temperature:",
        best_config["temperature"]
    )

    print(
        "MLP weight:",
        best_config["mlp_weight"]
    )

    print(
        "MF weight:",
        1 - best_config["mlp_weight"]
    )

    print(f"Tuning RMSE: {best_rmse:.4f}")
    print(f"Evaluation RMSE: {final_rmse:.4f}")

    print(
        f"Evaluation baseline: {baseline:.4f}"
    )

    print(
        f"Estimated score: "
        f"{kaggle_score(final_rmse):.2f}"
    )

    print(
        f"Full validation RMSE "
        f"(includes tuning rows): "
        f"{rmse(best_predictions, targets):.4f}"
    )

    return best_config


# ============================================================
# Generate submission
# ============================================================

def generate_submission(
    classifier,
    num_classes,
    mlp_matrix,
    mf_matrix,
    config
):

    test_df = pd.read_csv(TEST_CSV)

    logits, idx1, idx2 = prepare_data(
        test_df,
        classifier,
        num_classes
    )

    weight = config["mlp_weight"]

    combined_matrix = (
        weight * mlp_matrix
        + (1 - weight) * mf_matrix
    )

    predictions = predict_soft(
        logits,
        idx1,
        idx2,
        combined_matrix,
        config["temperature"]
    )

    predictions = np.clip(
        predictions, 0, 10
    )

    assert np.isfinite(predictions).all()

    sample = pd.read_csv(SAMPLE_SUBMISSION)

    assert len(sample) == len(test_df)
    assert len(predictions) == len(sample)
    assert sample["row_id"].is_unique

    sample["result"] = predictions

    assert not sample["result"].isna().any()

    sample = sample[["row_id", "result"]]

    sample.to_csv(
        SUBMISSION_PATH,
        index=False
    )

    print("\nSUBMISSION CREATED")
    print("Path:", SUBMISSION_PATH)
    print("Rows:", len(sample))
    print("Minimum:", predictions.min())
    print("Maximum:", predictions.max())
    print("Mean:", predictions.mean())
    print("Std:", predictions.std())

    print(sample.head(10))


# ============================================================
# Main
# ============================================================

def main():

    classifier, classifier_mapping = (
        load_classifier()
    )

    num_classes = len(classifier_mapping)

    mlp, mlp_mapping = load_id_model(
        MLP_PATH,
        EmbeddingMLP
    )

    mf, mf_mapping = load_id_model(
        MF_PATH,
        MatrixFactorization
    )

    print("\nBuilding matchup matrices...")

    mlp_matrix = build_matchup_matrix(
        mlp,
        classifier_mapping,
        mlp_mapping
    )

    mf_matrix = build_matchup_matrix(
        mf,
        classifier_mapping,
        mf_mapping
    )

    best_config = {
        "temperature": 1.5,
        "mlp_weight": 0.75
    }

    generate_submission(
        classifier,
        num_classes,
        mlp_matrix,
        mf_matrix,
        best_config
    )


if __name__ == "__main__":
    main()
