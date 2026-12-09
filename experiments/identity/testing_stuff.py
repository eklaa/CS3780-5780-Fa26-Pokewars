from scipy.ndimage import median_filter, gaussian_filter
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import numpy as np
import os

DATA_DIR=""

df = pd.read_csv("./data/train.csv")

samples = df.dropna(
    subset=["pokemon_id1"]
).sample(8, random_state=42)

labeled = pd.concat([
    df[["noisy_image1", "pokemon_id1"]].rename(
        columns={
            "noisy_image1": "image",
            "pokemon_id1": "id"
        }
    ),
    df[["noisy_image2", "pokemon_id2"]].rename(
        columns={
            "noisy_image2": "image",
            "pokemon_id2": "id"
        }
    )
]).dropna().drop_duplicates("image")

ids = labeled["id"].drop_duplicates().sample(
    5, random_state=42
)

fig, axes = plt.subplots(5, 8, figsize=(16, 10))

for i, pid in enumerate(ids):
    subset = labeled[labeled["id"] == pid]
    samples = subset.sample(
        min(8, len(subset)), random_state=42
    )

    for ax in axes[i]:
        ax.axis("off")

    for j, (_, row) in enumerate(samples.iterrows()):
        path = os.path.join(DATA_DIR, row["image"])

        img = Image.open(path).convert("L")
        img = np.array(img, dtype=np.float32) / 255.0
        img = median_filter(img, size=3)

        axes[i, j].imshow(
            img, cmap="gray", vmin=0, vmax=1
        )
        axes[i, j].set_title(f"ID: {int(pid)}")

plt.tight_layout()
plt.show()