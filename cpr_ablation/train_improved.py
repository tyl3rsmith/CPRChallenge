#!/usr/bin/env python3

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

from dataset import (CPRDataset, train_df, label_columns, transform, POSE_DIR, FLOW_DIR, VideoAugment)
from models import MultimodalCPRModel

# hyperparameters
RANDOM_STATE = 42
BATCH_SIZE = 4
EPOCHS = 20
LAYER3_LEARNING_RATE = 1e-5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 5
NUM_WORKERS = 2

# directory used to store trained model checkpoints that have been tweaked
OUTPUT_DIR = Path("checkpoints_improved")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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

    train_frame = train_df.iloc[train_idx]
    val_frame = train_df.iloc[val_idx]

    # init train dataset
    train_dataset = CPRDataset(
        df=train_frame, split="train", transform=transform,
        pose_dir=POSE_DIR, flow_dir=FLOW_DIR,
        labels=label_columns, augment=VideoAugment()
    )

    # init val dataset
    val_dataset = CPRDataset(
        df=val_frame, split="train", transform=transform,
        pose_dir=POSE_DIR, flow_dir=FLOW_DIR,
        labels=label_columns, augment=None
    )

    # calculate one positive weight per label using no validation examples
    train_targets = train_frame[label_columns].to_numpy(dtype=np.float32)
    positive_counts = train_targets.sum(axis=0)
    negative_counts = train_targets.shape[0] - positive_counts

    if np.any(positive_counts == 0):
        missing = [label_columns[i] for i, count in enumerate(positive_counts) if count == 0]
        raise ValueError(f"No positive training examples for labels: {missing}")

    pos_weight = torch.tensor(negative_counts / positive_counts, dtype=torch.float32)

    print(f"Training videos: {len(train_dataset)}")
    print(f"Validation videos: {len(val_dataset)}")
    print("Training positive counts:", positive_counts.astype(int))
    print("Training negative counts:", negative_counts.astype(int))
    print("BCE positive weights:", np.round(pos_weight.numpy(), 3))

    return train_dataset, val_dataset, pos_weight


def configure_trainable_layers(model):
    """
    The stem, layer1, and layer2 are frozen.

    Layer3 and layer4 remain trainable.
    
    Args:
        model: Multimodal CPR model being configured.
    """

    # rgb encoder backbone
    backbone = model.rgb_encoder.backbone

    # freeze stem/layer1/layer2 and fine-tune layer3/layer4.
    for layer in (backbone.stem, backbone.layer1, backbone.layer2):
        for parameter in layer.parameters():
            parameter.requires_grad = False

    for layer in (backbone.layer3, backbone.layer4):
        for parameter in layer.parameters():
            parameter.requires_grad = True


def set_training_mode(model):
    """
    Set the model to training mode while keeping frozen layers
    in evaluation mode.

    Args:
        model: Model being trained.
    """

    # set the model to training mode
    model.train()
    backbone = model.rgb_encoder.backbone

    # keep frozen RGB layers in eval mode.
    # only train layer3 and layer4
    backbone.stem.eval()
    backbone.layer1.eval()
    backbone.layer2.eval()
    backbone.layer3.train()
    backbone.layer4.train()


def forward_model(model, rgb, flow, pose, use_flow, use_pose):
    """
    Run a forward pass using the selected input modalities.

    The RGB input is always passed to the model. Optical flow and
    pose features are only passed when they are enabled for the
    current experiment.

    Args:
        model: CPR classification model.
        rgb: RGB video batch.
        flow: Optical flow feature batch.
        pose: Pose feature batch.
        use_flow (bool): Whether optical flow is enabled.
        use_pose (bool): Whether pose features are enabled.

    Returns:
        torch.Tensor: Raw prediction logits for each CPR label.
    """

    return model(rgb=rgb, flow=flow if use_flow else None, pose=pose if use_pose else None,)


def make_optimizer(model):
    """
    Create the AdamW optimizer with separate learning rates.

    Layer3 receives a smaller learning rate because it is part of
    the pretrained backbone. All other trainable parameters use
    the regular learning rate.

    Args:
        model: Model whose trainable parameters will be optimized.

    Returns:
        torch.optim.AdamW: Optimizer for the current experiment.
    """

    # trainable parameters in layer 3
    layer3_parameters = [p for p in model.rgb_encoder.backbone.layer3.parameters() if p.requires_grad]
    layer3_ids = {id(p) for p in layer3_parameters}

    # all other trainable parameters not in layer 3
    other_parameters = [p for p in model.parameters() if p.requires_grad and id(p) not in layer3_ids]

    # use a smaller LR for layer 3
    return torch.optim.AdamW(
        [
            {"params": layer3_parameters, "lr": LAYER3_LEARNING_RATE},
            {"params": other_parameters, "lr": LEARNING_RATE},
        ],
        weight_decay=WEIGHT_DECAY, # regularizer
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

    # set the model to training mode and track loss
    set_training_mode(model)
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

        # do a forward pass and get the logits
        logits = forward_model(model, rgb, flow, pose, use_flow, use_pose)

        # compute the loss
        loss = criterion(logits, targets)

        # backprop and update params
        loss.backward()
        optimizer.step()
        
        # accumulate loss
        batch_size = rgb.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    # return average loss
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

    # set the model to evaluation mode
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
    return total_loss / total_samples, all_logits, all_targets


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


def train_experiment(name, use_flow, use_pose, train_loader, val_loader, pos_weight, epochs,):
    """
    Train one version of the CPR model.

    This function handles model initialization, layer configuration,
    optimizer setup, training, validation, early stopping, and
    checkpoint saving.

    The selected model configuration depends on whether optical
    flow and pose features are enabled.

    Args:
        name (str): Name used to identify the experiment.
        use_flow (bool): Whether optical flow is included.
        use_pose (bool): Whether pose features are included.
        train_loader: DataLoader for the training dataset.
        val_loader: DataLoader for the validation dataset.
        pos_weight (torch.Tensor): Positive class weights.
        epochs (int): Maximum number of training epochs.

    Returns:
        dict: Summary of the experiment and saved checkpoint.
    """

    print("\n" + "=" * 60)
    print(f"Starting experiment: {name}")
    print("=" * 60)

    # init the model with pretrained rgb weights
    # the flow and pose branches are enabled based on the experiment
    model = MultimodalCPRModel(
        num_labels=len(label_columns),
        use_flow=use_flow,
        use_pose=use_pose,
        pretrained=True
    ).to(DEVICE)

    # freeze the earlier RGB layers and fine-tune the later ones
    configure_trainable_layers(model)

    # parameters that will actually be updated
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]

    print("Trainable parameters:", sum(p.numel() for p in trainable_parameters),)

    # optimizer with weighted bce loss
    optimizer = make_optimizer(model)

    # positive weights help the model account for the smaller number of positive examples in the training data
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))

    # cosine annealing gradually reduces the learning rate during training based on the maximum epoch count
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=1e-6
    )

    # track the model state that produces the lowest validation loss.
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):

        # train the model
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, use_flow, use_pose)

        # update the learning rate
        scheduler.step()

        # evaluate on the validation data
        val_loss, val_logits, val_targets = evaluate(model, val_loader, criterion, use_flow, use_pose,)

        # calculate f1 using the default threshold
        val_f1 = calculate_macro_f1(val_logits, val_targets, np.full(len(label_columns), 0.5))

        lrs = [group["lr"] for group in optimizer.param_groups]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Macro F1: {val_f1:.4f} | "
            f"LR layer3: {lrs[0]:.2e} | "
            f"LR other: {lrs[1]:.2e}"
        )

        # track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

            # reset the patience counter after an improvement
            patience_counter = 0

        else:
            # increment the patience counter after no improvement
            patience_counter += 1

        # early stop when we reach max patience
        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced.")

    # load the model weights from the best validation epoch
    model.load_state_dict(best_state)

    # run validation again using the restored best model
    _, val_logits, val_targets = evaluate(model, val_loader, criterion, use_flow, use_pose)

    # find the best threshold for each label.
    thresholds = tune_thresholds(val_logits, val_targets)

    # calculate f1 using the optimized thresholds.
    tuned_f1 = calculate_macro_f1(val_logits, val_targets, thresholds)
    print(f"\n{name} results:")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Tuned validation macro F1: {tuned_f1:.4f}")
    print("Thresholds:", np.round(thresholds, 3))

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
            "layer3_learning_rate": LAYER3_LEARNING_RATE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        checkpoint_path,
    )

    print(f"Saved checkpoint: {checkpoint_path}")

    return {
        "experiment": name,
        "best_val_loss": best_val_loss,
        "val_macro_f1": tuned_f1,
        "checkpoint": str(checkpoint_path),
    }


def main():
    """
    Run the selected CPR training experiment or experiments.

    Command-line arguments control which model configuration is
    trained, the number of epochs, and the batch size.

    After training, the experiment results are saved to a CSV file.
    """

    # custom cli args so different model configurations can be trained without changing the code
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["rgb", "rgb_flow", "rgb_pose", "all"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    set_seed()
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # training and validation datasets
    train_data, val_data, pos_weight = create_datasets()

    # training loader shuffles the videos so the model sees batches in a different order during each epoch
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    
    experiments = {
        "rgb": (False, False),
        "rgb_flow": (True, False),
        "rgb_pose": (False, True),
        "rgb_flow_pose": (True, True),
    }

    # select the experiment from the cli arg
    selected = (
        list(experiments.keys())
        if args.mode == "all"
        else [args.mode]
    )

    results = []
    # train each selected experiment and save its results
    for name in selected:
        use_flow, use_pose = experiments[name]
        results.append(train_experiment(name, use_flow, use_pose, train_loader, val_loader, pos_weight, args.epochs))

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_DIR / "results_improved.csv", index=False
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)
    print(
        results_df[
            ["experiment", "best_val_loss", "val_macro_f1"]
        ].to_string(index=False)
    )
    print(f"\nResults saved to {OUTPUT_DIR / 'results_improved.csv'}")


if __name__ == "__main__":
    main()
