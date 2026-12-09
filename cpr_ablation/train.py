#!/usr/bin/env python3

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

from dataset import (
    CPRDataset,
    train_df,
    label_columns,
    transform,
    POSE_DIR,
    FLOW_DIR,
)

from models import MultimodalCPRModel
from dataset import VideoAugment

# hyperparameters
RANDOM_STATE = 42
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 3
NUM_WORKERS = 2

# directory used to store trained model checkpoints
OUTPUT_DIR = Path("checkpoints")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=RANDOM_STATE):
    """
    Sets the seeds for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_datasets():
    """
    Split the dataset into training and validation sets.

    Uses GroupShuffleSplit with the 'take' column as the grouping
    variable. This ensures that videos belonging to the same take
    are not split between training and validation.

    Training data receives video augmentation, while validation
    data does not.

    Returns:
        tuple: Training and validation CPRDataset instances.
    """

    # create two random splits isolate groups across splits
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)

    # groups videos by their recording take
    train_idx, val_idx = next(splitter.split(train_df, groups=train_df["take"]))

    # init train dataset
    train_dataset = CPRDataset(
        df=train_df.iloc[train_idx],
        split="train",
        transform=transform,
        pose_dir=POSE_DIR,
        flow_dir=FLOW_DIR,
        labels=label_columns,
        augment=VideoAugment()
    )

    # init val dataset
    val_dataset = CPRDataset(
        df=train_df.iloc[val_idx],
        split="train",
        transform=transform,
        pose_dir=POSE_DIR,
        flow_dir=FLOW_DIR,
        labels=label_columns,
        augment=None
    )

    print(f"Training videos: {len(train_dataset)}")
    print(f"Validation videos: {len(val_dataset)}")

    return train_dataset, val_dataset


def set_training_mode(model):
     """
    Set the model to training mode while keeping frozen RGB
    backbone layers in evaluation mode.

    The stem and layers 1-3 are frozen, so their parameters
    are not updated during training. Keeping them in evaluation
    mode also prevents BatchNorm running statistics from changing.

    Layer 4 remains trainable and is placed in training mode.
    """

    # set the model in train mode
    model.train()

    # these RGB layers are frozen
    model.rgb_encoder.backbone.stem.eval()
    model.rgb_encoder.backbone.layer1.eval()
    model.rgb_encoder.backbone.layer2.eval()
    model.rgb_encoder.backbone.layer3.eval()

    # layer 4 and the classifier remain trainable
    model.rgb_encoder.backbone.layer4.train()


def forward_model(model, rgb, flow, pose, use_flow, use_pose):
    """
    Perform a forward pass using the selected input modalities.

    RGB is always provided. Optical flow and pose are passed
    to the model only when their corresponding experiment
    configurations are enabled.

    Args:
        model: Multimodal CPR classification model.
        rgb: RGB video input.
        flow: Optical flow input.
        pose: Pose estimation input.
        use_flow (bool): Whether to use optical flow.
        use_pose (bool): Whether to use pose estimation.

    Returns:
        torch.Tensor: Predicted logits for each CPR label.
    """

    return model(
        rgb=rgb,
        flow=flow if use_flow else None,
        pose=pose if use_pose else None
    )


def train_one_epoch(model, loader, optimizer, criterion, use_flow, use_pose):
    """
    Train the model for one complete epoch.

    For every batch:
        1. Move inputs and targets to the selected device.
        2. Clear previously accumulated gradients.
        3. Perform a forward pass.
        4. Calculate binary cross-entropy loss.
        5. Backpropagate gradients.
        6. Update trainable model parameters.

    Args:
        model: Model being trained.
        loader: Training DataLoader.
        optimizer: Optimizer used to update model parameters.
        criterion: Loss function.
        use_flow (bool): Whether optical flow is enabled.
        use_pose (bool): Whether pose estimation is enabled.

    Returns:
        float: Average training loss across all samples.
    """

    # set the model in train mode and freeze earlier layers
    set_training_mode(model)

    # will track avg training loss.
    total_loss = 0.0
    total_samples = 0

    for rgb, flow, pose, targets in loader:
        
        # move models to the selected device
        rgb = rgb.to(DEVICE)
        flow = flow.to(DEVICE)
        pose = pose.to(DEVICE)
        targets = targets.to(DEVICE)

        # clear prior gradients.
        optimizer.zero_grad()

        # do a forward pass and get the output logits.
        logits = forward_model(model, rgb, flow, pose, use_flow, use_pose)

        # compute the loss.
        loss = criterion(logits, targets)

        # backpropagate and update parameters
        loss.backward()
        optimizer.step()

        batch_size = rgb.size(0)

        # accumulate loss
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate(model, loader, criterion, use_flow, use_pose):
    """
    Evaluate the model on the validation dataset.

    Disables gradient calculation because model parameters
    should not be updated during validation.

    Collects predictions and targets across all batches
    to calculate metrics after the complete validation pass.

    Args:
        model: Model being evaluated.
        loader: Validation DataLoader.
        criterion: Loss function.
        use_flow (bool): Whether optical flow is enabled.
        use_pose (bool): Whether pose estimation is enabled.

    Returns:
        tuple:
            - float: Average validation loss.
            - numpy.ndarray: Predicted logits.
            - numpy.ndarray: Ground-truth labels.
    """

    # set the model in evaluation mode
    model.eval()
    
    # track average loss
    total_loss = 0.0
    total_samples = 0

    # track history of predictions
    all_logits = []
    all_targets = []
    
    with torch.no_grad():
        
        for rgb, flow, pose, targets in loader:
            
            # move models to the selected device.
            rgb = rgb.to(DEVICE)
            flow = flow.to(DEVICE)
            pose = pose.to(DEVICE)
            targets = targets.to(DEVICE)

            # do a forward pass and get the output logits.
            logits = forward_model(model, rgb, flow, pose, use_flow, use_pose)

            # compute the loss
            loss = criterion(logits, targets)

            batch_size = rgb.size(0)

            # accumulate loss.
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # track history
            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())

    # compute and return metrics
    all_logits = torch.cat(all_logits).numpy()
    all_targets = torch.cat(all_targets).numpy()

    val_loss = total_loss / total_samples

    return val_loss, all_logits, all_targets


def tune_thresholds(logits, targets):
    """
    Find the best classification threshold independently
    for each CPR label.

    Converts model logits into probabilities using the sigmoid
    function, then tests thresholds from 0.10 to 0.90.

    The threshold producing the highest individual label F1
    score is selected for each label.

    Args:
        logits (numpy.ndarray): Raw model predictions.
        targets (numpy.ndarray): Ground-truth binary labels.

    Returns:
        numpy.ndarray: Best threshold for each label.
    """
    
    # comvert logits into probabilities using sigmoid calculation.
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    
    # generate thresholds
    thresholds = np.arange(0.05, 0.99, 0.01)
    
    # track best threshold for each class label
    best_thresholds = []

    for label_idx in range(targets.shape[1]):

        best_f1 = -1.0
        best_threshold = 0.5
        
        # save the threshold which produces the highest f1 for each label
        for threshold in thresholds:

            predictions = (probabilities[:, label_idx] >= threshold).astype(int)

            score = f1_score(targets[:, label_idx], predictions, zero_division=0)

            if score > best_f1:
                best_f1 = score
                best_threshold = threshold

        best_thresholds.append(best_threshold)

    return np.array(best_thresholds)


def calculate_macro_f1(logits, targets, thresholds):
    """
    Calculate the macro F1 score using specified thresholds.

    Converts logits into probabilities, applies an individual
    threshold to each label, and calculates macro F1.

    Macro F1 calculates the F1 score independently for every
    label and averages the results, giving each label equal weight.

    Args:
        logits (numpy.ndarray): Raw model predictions.
        targets (numpy.ndarray): Ground-truth binary labels.
        thresholds (numpy.ndarray): Classification threshold
            assigned to each label.

    Returns:
        float: Macro F1 score across all labels.
    """

    # convert logits into probabilities using the sigmoid calculation.
    probabilities = 1.0 / (1.0 + np.exp(-logits))

    # get binary predictions based on individual optimized thresholds
    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(int)

    return f1_score(targets, predictions, average="macro", zero_division=0)


def train_experiment(name, use_flow, use_pose, train_loader, val_loader, epochs):
    """
    Train and evaluate one multimodal experiment configuration.

    Creates a new pretrained model, trains it using the specified
    input modalities, and tracks the checkpoint with the lowest
    validation loss.

    After training:
        1. Restores the best model checkpoint.
        2. Tunes individual label thresholds.
        3. Calculates tuned validation macro F1.
        4. Saves model weights, thresholds, and experiment metadata.

    Args:
        name (str): Experiment name.
        use_flow (bool): Whether optical flow is enabled.
        use_pose (bool): Whether pose estimation is enabled.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        epochs (int): Maximum number of training epochs.

    Returns:
        dict: Experiment name, best validation loss,
            tuned macro F1, and checkpoint location.
    """

    print("\n" + "=" * 60)
    print(f"Starting experiment: {name}")
    print("=" * 60)

    # create the model
    model = MultimodalCPRModel(
        num_labels=len(label_columns),
        use_flow=use_flow,
        use_pose=use_pose,
        pretrained=True
    ).to(DEVICE)

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    # create the optimizer
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # using the bce with logits loss function
    criterion = nn.BCEWithLogitsLoss()

    # track metrics
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):

        # train the model for one epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, use_flow, use_pose)

        # validate the model
        val_loss, val_logits, val_targets = evaluate(model, val_loader, criterion, use_flow, use_pose)

        # calculate macro F1 using the default 0.5 threshold
        default_thresholds = np.full(len(label_columns), 0.5)

        val_f1 = calculate_macro_f1(val_logits, val_targets,default_thresholds)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Macro F1: {val_f1:.4f}"
        )

        # update metrics
        # increase the patience counter while loss isn't improving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    # restore the best validation-loss checkpoint
    model.load_state_dict(best_state)

    # optimize thresholds using the restored model
    _, val_logits, val_targets = evaluate(model, val_loader, criterion, use_flow, use_pose)

    thresholds = tune_thresholds(val_logits, val_targets)

    # compute the optimized f1 scores
    tuned_f1 = calculate_macro_f1(val_logits, val_targets, thresholds)

    print(f"\n{name} results:")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Tuned validation macro F1: {tuned_f1:.4f}")

    # save checkpoint and thresholds.
    checkpoint_path = OUTPUT_DIR / f"{name}.pt"

    torch.save(
        {
            "model_state_dict": best_state,
            "use_flow": use_flow,
            "use_pose": use_pose,
            "thresholds": thresholds,
            "label_columns": label_columns,
            "best_val_loss": best_val_loss,
            "val_macro_f1": tuned_f1,
        },
        checkpoint_path
    )

    print(f"Saved checkpoint: {checkpoint_path}")

    return {
        "experiment": name,
        "best_val_loss": best_val_loss,
        "val_macro_f1": tuned_f1,
        "checkpoint": str(checkpoint_path)
    }


def main():
    """
    Parse command-line arguments and run the selected experiments.

    Initializes random seeds, creates training and validation
    datasets, constructs DataLoaders, and executes one or more
    model configurations.

    Finally, saves a CSV containing the results of all selected
    experiments and prints a comparison table.
    """

    parser = argparse.ArgumentParser()
    
    # select which model(s) to use
    parser.add_argument(
        "--mode",
        choices=["rgb", "rgb_flow", "rgb_pose", "all"],
        default="all"
    )

    # set the number of epochs
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )   

    # set the batch size
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    set_seed()

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # create the datasets and their loaders
    train_data, val_data = create_datasets()

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    experiments = {
        "rgb": (False, False),
        "rgb_flow": (True, False),
        "rgb_pose": (False, True),
        "rgb_flow_pose": (True, True)
    }

    # select expirements from the command line
    selected = (
        list(experiments.keys())
        if args.mode == "all"
        else [args.mode]
    )

    results = []

    for name in selected:
        # only add flow and pose if needed based on the experiment
        use_flow, use_pose = experiments[name]

        # train and track results
        result = train_experiment(
            name,
            use_flow,
            use_pose,
            train_loader,
            val_loader,
            args.epochs
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_DIR / "results_tweaked.csv", index=False)

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)

    print(results_df[["experiment", "best_val_loss", "val_macro_f1"]].to_string(index=False))
    print("\nResults saved to checkpoints/results_tweaked.csv")


if __name__ == "__main__":
    main()
