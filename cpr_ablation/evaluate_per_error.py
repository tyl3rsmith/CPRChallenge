#!/usr/bin/env python3

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
from pathlib import Path

from dataset import (
    CPRDataset,
    train_df,
    label_columns,
    transform,
    POSE_DIR,
    FLOW_DIR,
)

from models import MultimodalCPRModel


SEED = 42
BATCH_SIZE = 4
NUM_WORKERS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_DIR = Path("checkpoints")

# model configurations to evaluate
EXPERIMENTS = {
    "rgb": (False, False),
    "rgb_flow": (True, False),
    "rgb_pose": (False, True),
    "rgb_flow_pose": (True, True),
}


def create_validation_loader():
    """
    Create the validation DataLoader using the same split as training.

    GroupShuffleSplit uses the recording take as the grouping variable.
    This ensures that videos from the same take are not separated
    between training and validation.

    Validation data does not receive augmentation so that the
    evaluation results remain consistent.

    Returns:
        DataLoader: DataLoader containing the validation videos.
    """

    # recreate the same train/val split used during training
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=SEED
    )

    _, val_idx = next(splitter.split(train_df, groups=train_df["take"]))

    # create val dataset
    val_dataset = CPRDataset(
        df=train_df.iloc[val_idx],
        split="train",
        transform=transform,
        pose_dir=POSE_DIR,
        flow_dir=FLOW_DIR,
        labels=label_columns,
        augment=None
    )
    
    # create val data laoder to process data in batches
    return DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )


def evaluate_checkpoint(name, loader):
    """
    Evaluate one saved model checkpoint on the validation dataset.

    The checkpoint is loaded and its model configuration is checked
    against the experiment settings. Predictions are then collected
    for every validation video.

    F1 scores are calculated separately for each CPR label using
    both a fixed threshold of 0.5 and the optimized thresholds
    saved during training.

    Args:
        name (str): Name of the experiment and checkpoint.
        loader (DataLoader): Validation DataLoader.

    Returns:
        tuple:
            - dict: Per-label F1 scores using a fixed threshold.
            - dict: Per-label F1 scores using optimized thresholds.
    """

    # locate checkpoit
    checkpoint_path = CHECKPOINT_DIR / f"{name}.pt"

    # load checkpoint for this experiment
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    # use flow and/or pose if the expirement uses it
    use_flow, use_pose = EXPERIMENTS[name]

    assert checkpoint["use_flow"] == use_flow
    assert checkpoint["use_pose"] == use_pose

    if list(checkpoint["label_columns"]) != list(label_columns):
        raise ValueError(f"Label order mismatch in {name}")

    # recreate the model architecture
    model = MultimodalCPRModel(
        num_labels=len(label_columns),
        use_flow=use_flow,
        use_pose=use_pose,
        pretrained=False
    ).to(DEVICE)

    # load saved weights and set the model to eval mode
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_logits = []
    all_targets = []

    with torch.no_grad():

        for rgb, flow, pose, targets in loader:
            
            # move models to device
            rgb = rgb.to(DEVICE)
            flow = flow.to(DEVICE)
            pose = pose.to(DEVICE)
            
            # forward pass of enabled modalities, get the logits
            logits = model(rgb=rgb, flow=flow if use_flow else None, pose=pose if use_pose else None)

            all_logits.append(logits.cpu().numpy())
            all_targets.append(targets.numpy())

    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # convert logits into probabilities.
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))

    # compare using the same 0.5 threshold for every model
    fixed_predictions = (probabilities >= 0.5).astype(int)

    # also evaluate using each checkpoint's saved thresholds
    thresholds = np.asarray(checkpoint["thresholds"])

    tuned_predictions = (probabilities >= thresholds.reshape(1, -1)).astype(int)

    fixed_scores = {}
    tuned_scores = {}

    for i, label in enumerate(label_columns):
        fixed_scores[label] = f1_score(targets[:, i], fixed_predictions[:, i], zero_division=0)
        tuned_scores[label] = f1_score(targets[:, i], tuned_predictions[:, i], zero_division=0)

    print(f"Finished evaluating {name}")

    return fixed_scores, tuned_scores


def main():
    """
    Evaluate all configured model checkpoints and save the results.

    Each model is evaluated using both fixed and optimized
    classification thresholds.

    The per-label results are saved to separate CSV files.
    The script also calculates the difference between each
    multimodal model and the RGB-only model.
    """

    print("Device:", DEVICE)

    loader = create_validation_loader()

    fixed_results = {}
    tuned_results = {}

    # evaluate each model on the same validation data loader
    for name in EXPERIMENTS:

        fixed, tuned = evaluate_checkpoint(name, loader)

        fixed_results[name] = fixed
        tuned_results[name] = tuned

    # save the results using fixed and optimized thresholds
    fixed_df = pd.DataFrame(fixed_results)
    fixed_df.index.name = "error"

    tuned_df = pd.DataFrame(tuned_results)
    tuned_df.index.name = "error"

    for name in ["rgb_flow", "rgb_pose", "rgb_flow_pose"]:
        fixed_df[f"{name}_change_vs_rgb"] = (fixed_df[name] - fixed_df["rgb"])

    fixed_df.to_csv(CHECKPOINT_DIR / "per_error_f1_fixed_threshold.csv")
    tuned_df.to_csv(CHECKPOINT_DIR / "per_error_f1_tuned_threshold.csv")

    print("\nPER-ERROR F1: FIXED THRESHOLD (0.5)")
    print(fixed_df.round(3).to_string())

    print("\nPER-ERROR F1: SAVED OPTIMIZED THRESHOLDS")
    print(tuned_df.round(3).to_string())

    print("\nSaved results to checkpoints/")


if __name__ == "__main__":
    main()
