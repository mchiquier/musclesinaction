"""Run the bundled pose-to-EMG transformer on one MIA joints3d.npy clip."""
import argparse
from pathlib import Path

import numpy as np
import torch

from musclesinaction.models.modelposetoemg import TransformerEnc


def predict(joints, subject, device="cuda"):
    if subject not in range(10):
        raise ValueError("Expected a MIA subject number from 0 to 9")
    if joints.ndim != 3 or joints.shape[0] != 30 or joints.shape[1] < 25 or joints.shape[2] != 3:
        raise ValueError(f"Expected (30, J, 3) with J >= 25, got {joints.shape}")
    if joints.dtype.kind not in "fiu":
        raise ValueError("Expected real joint coordinates")
    pose = joints[:, :25, :].astype(np.float32)
    if not np.isfinite(pose).all():
        raise ValueError("Non-finite coordinate in the first 25 joints")

    if not hasattr(torch.serialization, "safe_globals"):
        raise RuntimeError("Use a recent PyTorch build (2.6+) with safe_globals for this example.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The pose-to-EMG transformer requires CUDA for its conditioning tensor.")

    root = Path(__file__).resolve().parents[2]
    path = root / "pretrained-checkpoints/generalization_new_cond_clean_posetoemg/model_100.pth"
    # The training checkpoint includes an argparse.Namespace in train_args.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TransformerEnc(**dict(checkpoint["model_args"], device=device))
    model.load_state_dict(checkpoint["my_model"])
    model.to(device).eval()

    # Match MyMuscleDataset's Subject0 through Subject9 conditioning.
    condition = torch.tensor([[(10 - subject) / 10]], device=device)
    with torch.no_grad():
        prediction = model(torch.from_numpy(pose).reshape(1, 30, 75).to(device), condition)
    return prediction[0].T.cpu().numpy()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joints", help="Path to joints3d.npy")
    parser.add_argument("output", help="New .npy file for the predicted EMG")
    parser.add_argument("--subject", type=int, required=True, help="MIA subject number (0-9)")
    args = parser.parse_args()
    result = predict(np.load(args.joints, allow_pickle=False), args.subject, device)
    with open(args.output, "xb") as output:
        np.save(output, result)


if __name__ == "__main__":
    main()
