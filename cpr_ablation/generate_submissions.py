#!/usr/bin/env python3

import sys
sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from cpr_data import data_file, check_submission

from dataset import (CPRDataset, transform, POSE_DIR, FLOW_DIR)

from models import MultimodalCPRModel


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 4
NUM_WORKERS = 2

# CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR = Path("checkpoints_improved")
SUBMISSION_DIR = Path("submissions")

SUBMISSION_DIR.mkdir(exist_ok=True)

# EXPERIMENTS = {
#     "rgb": {
#         "checkpoint": CHECKPOINT_DIR / "rgb.pt",
#         "use_flow": False,
#         "use_pose": False
#     },
#     "rgb_flow": {
#         "checkpoint": CHECKPOINT_DIR / "rgb_flow.pt",
#         "use_flow": True,
#         "use_pose": False
#     },
#     "rgb_pose": {
#         "checkpoint": CHECKPOINT_DIR / "rgb_pose.pt",
#         "use_flow": False,
#         "use_pose": True
#     },
#     "rgb_flow_pose": {
#         "checkpoint": CHECKPOINT_DIR / "rgb_flow_pose.pt",
#         "use_flow": True,
#         "use_pose": True
#     }
# }

EXPERIMENTS = {
    "rgb_improved": {
        "checkpoint": CHECKPOINT_DIR / "rgb.pt",
        "use_flow": False,
        "use_pose": False
    }
}


def load_test_data():

    sample_path = data_file("sample_submission.csv")
    sample = pd.read_csv(sample_path)
    test_df = sample[["video_id"]].copy()
    label_columns = list(sample.columns[1:])

    print("Test videos:", len(test_df))
    print("Number of labels:", len(label_columns))

    return test_df, sample, label_columns


def check_feature_files(test_df, use_flow, use_pose):

    missing_flow = []
    missing_pose = []

    if use_flow:
        for video_id in test_df["video_id"]:

            path = FLOW_DIR / f"{video_id}.npz"

            if not path.exists():
                missing_flow.append(video_id)

    if use_pose:
        for video_id in test_df["video_id"]:

            path = POSE_DIR / f"{video_id}.npz"

            if not path.exists():
                missing_pose.append(video_id)

    if missing_flow or missing_pose:

        print("\nMissing test features!")

        if missing_flow:
            print("Missing flow files:", len(missing_flow))
            print("Examples:", missing_flow[:10])

        if missing_pose:
            print("Missing pose files:", len(missing_pose))
            print("Examples:", missing_pose[:10])

        raise FileNotFoundError(
            "Generate the missing test flow/pose features first."
        )

def generate_submission(name, config, test_df, sample, label_columns):

    print("\n" + "=" * 60)
    print("Generating submission:", name)
    print("=" * 60)

    checkpoint_path = config["checkpoint"]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    use_flow = config["use_flow"]
    use_pose = config["use_pose"]

    # check required feature availability
    check_feature_files(test_df, use_flow, use_pose)

    # load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    checkpoint_labels = list(checkpoint["label_columns"])

    if checkpoint_labels != label_columns:
        raise ValueError(f"Label order mismatch in checkpoint {name}")

    if checkpoint["use_flow"] != use_flow:
        raise ValueError(f"Flow configuration mismatch: {name}")

    if checkpoint["use_pose"] != use_pose:
        raise ValueError(f"Pose configuration mismatch: {name}")

    thresholds = np.asarray(
        checkpoint["thresholds"],
        dtype=np.float32
    )

    # load saved model
    model = MultimodalCPRModel(num_labels=len(label_columns), use_flow=use_flow, use_pose=use_pose, pretrained=False).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    # test dataset
    test_dataset = CPRDataset(
        df=test_df,
        split="test",
        transform=transform,
        pose_dir=POSE_DIR,
        flow_dir=FLOW_DIR,
        labels=None,
        augment=None,
        use_flow=use_flow,
        use_pose=use_pose
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    all_probabilities = []
    all_indices = []


    with torch.no_grad():

        for rgb, flow, pose, indices in test_loader:

            rgb = rgb.to(DEVICE)
            flow = flow.to(DEVICE) if use_flow else None
            pose = pose.to(DEVICE) if use_pose else None

            # forward pass, get logits
            logits = model(rgb=rgb, flow=flow, pose=pose,)

            # convert logits to probabilities
            probabilities = torch.sigmoid(logits)

            all_probabilities.append(probabilities.cpu().numpy())
            all_indices.extend(indices.numpy())

            print(
                f"Processed {len(all_indices)}/"
                f"{len(test_dataset)} videos",
                end="\r"
            )

    probabilities = np.concatenate(all_probabilities,axis=0)

    all_indices = np.asarray(all_indices)

    # restore original test order
    order = np.argsort(all_indices)
    probabilities = probabilities[order]

    # apply optimized thresholds
    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(int)


    submission = sample.copy()
    submission[label_columns] = predictions
    check_submission(submission, sample)

    output_path = (
        SUBMISSION_DIR / f"submission_{name}_optimized2.csv"
    )

    submission.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")
    print("Submission shape:", submission.shape)

    return output_path


def main():

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    test_df, sample, label_columns = load_test_data()

    # generate a submission csv for each experiment
    for name, config in EXPERIMENTS.items():
        generate_submission(name, config, test_df, sample, label_columns)

    print("\nAll submissions generated successfully!")


if __name__ == "__main__":
    main()
