import torch
import glob

for path in sorted(glob.glob("models/checkpoints/*.pth")):
    print("\n" + "=" * 50)
    print(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    for key, value in checkpoint.items():
        if isinstance(value, (int, float, str, bool)):
            print(f"{key}: {value}")