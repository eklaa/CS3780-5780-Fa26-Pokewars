
import os
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from scipy.ndimage import (
    median_filter,
    gaussian_filter,
    label,
    binary_closing,
    binary_fill_holes
)

from experiments.identity.train_classifier import load_labeled_images


# ============================================================
# Configuration
# ============================================================

DATA_DIR = ""

NUM_POKEMON = 5
IMAGES_PER_POKEMON = 6

IMAGE_SIZE = 32
TARGET_SIZE = 26

RANDOM_STATE = 42


# ============================================================
# Load image
# ============================================================

def load_image(path):

    with Image.open(
        os.path.join(DATA_DIR, path)
    ) as image:

        img = np.array(
            image.convert("L"),
            dtype=np.uint8
        )

    assert img.shape == (32, 32)

    return img


# ============================================================
# Contrast normalization
# ============================================================

def normalize_contrast(img):

    img = img.astype(np.float32)

    low, high = np.percentile(
        img, [5, 95]
    )

    if high - low < 1:

        return img.astype(np.uint8)

    img = (img - low) / (high - low)

    img = np.clip(img, 0, 1)

    return (img * 255).astype(np.uint8)


# ============================================================
# Otsu thresholding
# ============================================================

def otsu_threshold(img):

    hist = np.bincount(
        img.ravel(),
        minlength=256
    ).astype(np.float64)

    probabilities = hist / hist.sum()

    values = np.arange(256)

    cumulative_prob = np.cumsum(
        probabilities
    )

    cumulative_mean = np.cumsum(
        probabilities * values
    )

    global_mean = cumulative_mean[-1]

    denominator = (
        cumulative_prob
        * (1 - cumulative_prob)
    )

    variance = np.zeros(256)

    valid = denominator > 1e-12

    variance[valid] = (

        (
            global_mean * cumulative_prob[valid]
            - cumulative_mean[valid]
        ) ** 2

        / denominator[valid]

    )

    return int(np.argmax(variance))


# ============================================================
# Estimate foreground mask
# ============================================================

def foreground_mask(img):

    smoothed = gaussian_filter(
        img.astype(np.float32),
        sigma=0.6
    ).astype(np.uint8)

    threshold = otsu_threshold(smoothed)

    # Estimate background brightness from image borders.

    border = np.concatenate([

        smoothed[0, :],
        smoothed[-1, :],
        smoothed[:, 0],
        smoothed[:, -1]

    ])

    background = np.median(border)

    # Support both dark and bright foregrounds.

    if background > threshold:

        mask = smoothed <= threshold

    else:

        mask = smoothed > threshold

    mask = binary_closing(
        mask,
        structure=np.ones((3, 3)),
        border_value=0
    ) | mask

    mask = binary_fill_holes(mask)

    # Find connected components.

    components, num_components = label(mask)

    if num_components == 0:

        return mask

    sizes = np.bincount(
        components.ravel()
    )

    sizes[0] = 0

    largest = sizes.max()

    # Retain the largest component and substantial
    # secondary components, such as detached limbs.

    keep = sizes >= max(
        4,
        largest * 0.15
    )

    keep[0] = False

    mask = keep[components]

    return mask


# ============================================================
# Foreground bounding box
# ============================================================

def get_bounding_box(mask, margin=2):

    ys, xs = np.where(mask)

    if len(xs) < 10:

        return None

    x_min = max(
        0, int(xs.min()) - margin
    )

    x_max = min(
        IMAGE_SIZE,
        int(xs.max()) + margin + 1
    )

    y_min = max(
        0, int(ys.min()) - margin
    )

    y_max = min(
        IMAGE_SIZE,
        int(ys.max()) + margin + 1
    )

    return (
        x_min,
        y_min,
        x_max,
        y_max
    )


# ============================================================
# Center and resize
# ============================================================

def center_and_resize(img, bbox):

    if bbox is None:

        return img.copy()

    x_min, y_min, x_max, y_max = bbox

    crop = img[
        y_min:y_max,
        x_min:x_max
    ]

    height, width = crop.shape

    if height == 0 or width == 0:

        return img.copy()

    scale = TARGET_SIZE / max(
        height, width
    )

    new_height = max(
        1, int(round(height * scale))
    )

    new_width = max(
        1, int(round(width * scale))
    )

    resized = Image.fromarray(crop).resize(

        (new_width, new_height),

        resample=Image.Resampling.BILINEAR

    )

    resized = np.array(resized)

    # Estimate the original background brightness.

    border = np.concatenate([

        img[0, :],
        img[-1, :],
        img[:, 0],
        img[:, -1]

    ])

    background = int(
        np.median(border)
    )

    canvas = np.full(

        (IMAGE_SIZE, IMAGE_SIZE),

        background,

        dtype=np.uint8

    )

    y_start = (
        IMAGE_SIZE - new_height
    ) // 2

    x_start = (
        IMAGE_SIZE - new_width
    ) // 2

    canvas[

        y_start:y_start + new_height,

        x_start:x_start + new_width

    ] = resized

    return canvas


# ============================================================
# Complete preprocessing
# ============================================================

def preprocess_versions(img):

    median = median_filter(
        img,
        size=3
    )

    contrast = normalize_contrast(
        median
    )

    mask = foreground_mask(
        contrast
    )

    bbox = get_bounding_box(mask)

    normalized = center_and_resize(
        contrast,
        bbox
    )

    normalized_original = center_and_resize(
        img,
        bbox
    )

    return [

        img,

        median,

        contrast,

        mask.astype(np.uint8) * 255,

        normalized,

        normalized_original

    ]


# ============================================================
# Visualization
# ============================================================

def visualize_pokemon(pokemon_id, rows):

    titles = [

        "Original",

        "Median",

        "Contrast",

        "Foreground mask",

        "Normalized",

        "Normalized original"

    ]

    num_images = len(rows)

    fig, axes = plt.subplots(

        num_images,

        len(titles),

        figsize=(13, 2.1 * num_images),

        squeeze=False

    )

    for row_index, (_, row) in enumerate(
        rows.iterrows()
    ):

        img = load_image(
            row["image"]
        )

        versions = preprocess_versions(
            img
        )

        for col_index, version in enumerate(
            versions
        ):

            ax = axes[
                row_index,
                col_index
            ]

            ax.imshow(

                version,

                cmap="gray",

                vmin=0,

                vmax=255,

                interpolation="nearest"

            )

            ax.axis("off")

            if row_index == 0:

                ax.set_title(
                    titles[col_index],
                    fontsize=11
                )

    fig.suptitle(

        f"Pokemon ID: {pokemon_id}",

        fontsize=16

    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_path = (
        f"preprocessing_{pokemon_id}.png"
    )

    plt.savefig(

        output_path,

        dpi=150,

        bbox_inches="tight"

    )

    print("Saved:", output_path)

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():

    labeled, id_to_class = (
        load_labeled_images()
    )

    print(
        "Unique labeled images:",
        len(labeled)
    )

    print(
        "Pokemon classes:",
        len(id_to_class)
    )

    counts = labeled["id"].value_counts()

    eligible_ids = counts[
        counts >= IMAGES_PER_POKEMON
    ].index.to_numpy()

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    selected_ids = rng.choice(

        eligible_ids,

        size=min(
            NUM_POKEMON,
            len(eligible_ids)
        ),

        replace=False

    )

    print(
        "Selected Pokemon:",
        selected_ids
    )

    for pokemon_id in selected_ids:

        rows = labeled[
            labeled["id"] == pokemon_id
        ].sample(

            n=IMAGES_PER_POKEMON,

            random_state=RANDOM_STATE

        )

        visualize_pokemon(
            pokemon_id,
            rows
        )

    print("\nDone!")


if __name__ == "__main__":

    main()
