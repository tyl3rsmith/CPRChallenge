#!/usr/bin/env python3

import sys
sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, classification_report

from tqdm.auto import tqdm

from cpr_data import data_file, video_file, load_video, check_submission

# Training Config
BATCH_SIZE = 4 # Number of videos processed together
EPOCHS = 20 # Number of full passes through training data

# Learning rates
# Only layer4 and the classifier are trainable.
LAYER4_LEARNING_RATE = 0.0001
CLASSIFIER_LEARNING_RATE = 0.001

# Regularizer
WEIGHT_DECAY = 0.001 

# Video preprocessing params
STRIDE = 4 # samples every fourth frame in the video
MAX_FRAMES = 16 # maximum number of frames passed into the model per video
VIDEO_SIZE = (171, 128) # spatial dimensions used when resizing video frames

# Validation Config
VALIDATION_SIZE = 0.2 # reserve 20% of dataset for validation
RANDOM_STATE = 42 # random seed to make the train/validation split reproducible

GROUP_COLUMN = "take" # column used to group related recordings when splitting training and validation data

# Classification thresholds
THRESHOLDS = np.arange(0.05, 1.00, 0.01) # threshold search range 0.05 to 0.99
DEFAULT_THRESHOLD = 0.5

# Data loading
NUM_WORKERS = 2 # using 2 subprocesses for DataLoader to load and preprocess videos

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    """
    Load the training data and official sample submission file.

    Reads the training labels and test video IDs, calculates the
    positive and negative distribution for each error label, and
    saves the label distribution to a CSV file.

    Returns:
        tuple: Contains:
            - train (pd.DataFrame): Training videos and their labels.
            - test (pd.DataFrame): Test video IDs.
            - sample (pd.DataFrame): Official submission template.
            - labels (list): Names of the 13 CPR error labels.
    """

    train_data_path = data_file("train.csv")
    sample_data_path = data_file("sample_submission.csv")

    train = pd.read_csv(train_data_path) # training data
    sample = pd.read_csv(sample_data_path) # sample submission format

    # Test video IDs will come from the sample submission
    test = sample[["video_id"]].copy()

    labels = list(sample.columns[1:]) # the 13 possible errors

    print(f"Number of training videos: {len(train)}")
    print(f"Number of test videos: {len(test)}")
    print(f"Number of labels: {len(labels)}")

    print("Errors per training video:", train[labels].sum(axis=1).value_counts().to_dict())

    # Calculates positive and negative examples for each error
    distribution = pd.DataFrame({
        "Error": labels,
        "Positive": train[labels].sum().values,
        "Negative": (len(train) - train[labels].sum()).values
    })

    distribution["Positive %"] = (distribution["Positive"] / len(train) * 100).round(2)
    distribution["Negative %"] = (distribution["Negative"] / len(train) * 100).round(2)

    print("\nLabel Distribution")
    print("------------------")
    print(distribution.to_string(index=False))

    distribution.to_csv("part1_label_distribution.csv", index=False)

    print("Unique takes:", train[GROUP_COLUMN].nunique())

    return train, test, sample, labels


class CPRDataset(Dataset):
    """
    Custom PyTorch Dataset for loading and preprocessing CPR videos.

    Loads video clips using the specified frame sampling settings,
    converts them into tensors, and applies the provided transformations.
    Optionally returns the corresponding CPR error labels.
    """

    def __init__(self, df, split, transform, labels=None):
        """
        Initialize the CPR video dataset.

        Args:
            df (pd.DataFrame): DataFrame containing video IDs and
                optionally their corresponding labels.
            split (str): Dataset split, either 'train' or 'test'.
            transform: Preprocessing transformations applied to videos.
            labels (list, optional): Names of the CPR error label columns.
                If None, the dataset returns videos without labels.
        """

        self.df = df.reset_index(drop=True)
        self.split = split # specifies which split the data comes from e.g. train or test
        self.transform = transform # preprocessing operations applied to videos
        self.labels = labels # the 13 error labels

    def __len__(self):
        """
        Return the total number of videos in the dataset.

        Returns:
            int: Number of video samples.
        """

        return len(self.df)

    # retrieve a video at idx
    def __getitem__(self, idx):
        """
        Load and preprocess a video at the specified index.

        Retrieves the video, samples frames, converts the frames into
        a tensor, and applies the preprocessing transformations.

        Args:
            idx (int): Index of the video to retrieve.

        Returns:
            tuple: If labels are available, returns the processed video
                tensor and its corresponding target labels.
                Otherwise, returns the video tensor and its index.
        """
        
        row = self.df.iloc[idx] # retrieve the row of data at idx corresponding to the video
        
        # get the video path and load the video
        video_path = video_file(row.video_id, self.split) 
        clip = load_video(video_path, stride=STRIDE, max_frames=MAX_FRAMES, size=VIDEO_SIZE)
        
        # convert the video into a tensor
        # 4d tensor: (Time, Height, Width, Channels) -> (Time, Channels, Height, Width)
        frames = torch.from_numpy(clip).permute(0, 3, 1, 2)

        # apply preprocessing transformations to the video
        clip = self.transform(frames)

        # return the labels (training data)
        if self.labels is not None:

            target = torch.tensor(row[self.labels].to_numpy(dtype=np.float32),dtype=torch.float32)
            return clip, target
        
        # return the video without labels (test data)
        return clip, idx


"""
Transfer Learning Approach:
    - Pretrained R(2+1)D-18 Video Classification Model which learned video features from Kinetics-400
    - I chose Kinetics-400 since the data contains general human-object and human-human interactions
    - We get useful features already learned like Movement, Motion patterns, Shapes and objects, Spatial and Temporal relationships
    - I will adapt it to the CPR dataset
    - I found the best results freezing the earlier layers and only training the final layer and the classifier
"""

def create_model(num_labels):
    """
    Initialize and configure a pretrained R(2+1)D-18 video model.

    Loads Kinetics-400 pretrained weights, replaces the original
    classifier with a new classifier for the CPR error labels, and
    freezes all layers except layer4 and the final classifier.

    Args:
        num_labels (int): Number of CPR error categories.

    Returns:
        tuple: The configured model and its associated preprocessing
            transformations.
    """

    # grab the model weights, create the model, and grab its transforms
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    model = r2plus1d_18(weights=weights)
    transform = weights.transforms() # preprocessing transformations associated with the pretrained weights

    # Replace the original 400-class classifier with 13-class classifier
    feature_dim = model.fc.in_features # original input size
    model.fc = nn.Linear(feature_dim, num_labels) # replace (feature_dim, 400) -> (feature_dim, 13 error labels)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze layer4
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Unfreeze new classifier
    for param in model.fc.parameters():
        param.requires_grad = True

    # move the model onto the selected device
    model = model.to(DEVICE)

    # monitoring logs
    print("\nModel configuration")
    print("-------------------")
    print("Feature dimension:", feature_dim)
    print("Number of labels:", num_labels)

    print("\nTrainable layers:")
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) # number of trainable params
    total = sum(p.numel() for p in model.parameters()) # count of all params

    print("Trainable parameters:", trainable)
    print("Total parameters:", total)

    return model, transform


"""
Adam optimizer that updates the trainable parts of the model
    - We are optimizing layer 4 and the fc layer
    - Using a higher lr for the fc layer since we're starting from scratch
"""

def create_optimizer(model):
    """
    Create an Adam optimizer for the trainable model parameters.

    Uses separate learning rates for layer4 and the final classifier,
    with weight decay applied as regularization.

    Args:
        model (torch.nn.Module): The configured R(2+1)D-18 model.

    Returns:
        torch.optim.Adam: Optimizer configured for the trainable layers.
    """

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.layer4.parameters(),
                "lr": LAYER4_LEARNING_RATE
            },
            {
                "params": model.fc.parameters(),
                "lr": CLASSIFIER_LEARNING_RATE
            }
        ],
        weight_decay=WEIGHT_DECAY # regularizer
    )

    return optimizer


def train_model(model, train_df, val_df, labels, transform, epochs):
    """
    Train the video classification model and optionally evaluate it.

    Creates training and validation DataLoaders, optimizes the model
    using binary cross-entropy with logits, and records training loss.
    When a validation set is provided, also calculates validation loss
    and macro-F1 and generates training history plots.

    Args:
        model (torch.nn.Module): Model being trained.
        train_df (pd.DataFrame): Training video data and labels.
        val_df (pd.DataFrame or None): Validation data. If None,
            validation is skipped.
        labels (list): CPR error label column names.
        transform: Video preprocessing transformations.
        epochs (int): Number of training epochs.

    Returns:
        torch.nn.Module: Trained model.
    """
    
    # get the training dataset and load it
    train_dataset = CPRDataset(train_df, "train", transform, labels=labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    # only create a validation loader when a validation set is provided
    val_loader = None

    if val_df is not None:
        val_dataset = CPRDataset(val_df, "train", transform, labels=labels)

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=(DEVICE.type == "cuda")
        )

    optimizer = create_optimizer(model) # adam optimizer
    criterion = nn.BCEWithLogitsLoss() # bce loss function

    # using this to track metrics for analysis in my report
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(epochs):

        # Set the model to train mode.
        model.train()
        
        # Earlier layers remain in evaluation mode.
        model.stem.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()

        # Only layer 4 and the classifier are being trained.
        model.layer4.train()
        model.fc.train()
        
        total_train_loss = 0.0
        total_train_videos = 0

        for clips, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} - Training"):
            
            # Transfer the data to the device either CPU or GPU
            # Dispatches both transfers back-to-back for better performance
            clips = clips.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            # clear previous gradients
            optimizer.zero_grad()

            # get the model predictions and compute the loss
            logits = model(clips)
            loss = criterion(logits, targets)

            # backpropogate and update params
            loss.backward()
            optimizer.step()
            
            # track loss
            batch_size = clips.size(0)
            total_train_loss += loss.item() * batch_size
            total_train_videos += batch_size

        # update loss history
        train_loss = total_train_loss / total_train_videos
        history["train_loss"].append(train_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Train Loss: {train_loss:.4f}",
            end=""
        )

        # validation (only for validation run)
        if val_loader is not None:
            
            # model is set to inference mode
            model.eval()

            # track history of model
            total_val_loss = 0.0
            total_val_videos = 0
            
            all_predictions = []
            all_targets = []

            with torch.no_grad():

                for clips, targets in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} - Validation"):
                    
                    # Transfer the data to the device either CPU or GPU
                    # Dispatches both transfers back-to-back for better performance
                    clips = clips.to(DEVICE, non_blocking=True)
                    targets = targets.to(DEVICE, non_blocking=True)

                    # run a forward pass and get a prediction then compute the loss
                    logits = model(clips)
                    loss = criterion(logits, targets)

                    # track history
                    batch_size = clips.size(0)
                    total_val_loss += loss.item() * batch_size
                    total_val_videos += batch_size

                    # turn predictions into probabilities
                    probabilities = logits.sigmoid()

                    # using default threshold to get binary predicitons
                    predictions = (probabilities >= DEFAULT_THRESHOLD).int()

                    all_predictions.append(predictions.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())

            val_loss = total_val_loss / total_val_videos

            all_predictions = np.concatenate(all_predictions, axis=0)
            all_targets = np.concatenate(all_targets, axis=0)

            val_macro_f1 = f1_score(all_targets, all_predictions, average="macro", zero_division=0)

            history["val_loss"].append(val_loss)
            history["val_macro_f1"].append(val_macro_f1)

            print(
                f" | Val Loss: {val_loss:.4f}"
                f" | Val Macro-F1: {val_macro_f1:.4f}"
            )

    # Generate plots only when a validation set exists
    if val_loader is not None:

        pd.DataFrame(history).to_csv("part1_training_history.csv", index=False)
        epoch_numbers = range(1, epochs + 1)

        # Loss plots
        plt.figure(figsize=(8, 5))
        plt.plot(epoch_numbers, history["train_loss"], marker="o", label="Training Loss")
        plt.plot(epoch_numbers, history["val_loss"], marker="o", label="Validation Loss")

        plt.xlabel("Epoch")
        plt.ylabel("BCE Loss")
        plt.title("Part 1: Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("part1_loss_curves.png", dpi=300)
        plt.show()

        # Macro-F1 curve
        plt.figure(figsize=(8, 5))
        plt.plot(epoch_numbers, history["val_macro_f1"], marker="o", label="Validation Macro-F1")

        plt.xlabel("Epoch")
        plt.ylabel("Macro-F1")
        plt.title("Part 1: Validation Macro-F1")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("part1_macro_f1.png", dpi=300)
        plt.show()

    return model


def predict_probabilities(model, df, split, transform):
    """
    Generate predicted probabilities for each CPR error category.

    Loads videos in batches, performs model inference, applies the
    sigmoid function to the output logits, and stores probabilities
    in their corresponding dataset positions.

    Args:
        model (torch.nn.Module): Trained classification model.
        df (pd.DataFrame): DataFrame containing video IDs.
        split (str): Dataset split, either 'train' or 'test'.
        transform: Video preprocessing transformations.

    Returns:
        np.ndarray: Array of predicted probabilities with shape
            (number of videos, number of labels).
    """

    # create the dataset and the data loader to generate batches
    dataset = CPRDataset(df, split, transform) # no labels this time during inference
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"))

    # setting the model to evaluation mode for predictions
    model.eval()

    # initialize probability matrix (number of videos, 13 error probabilities)
    probabilities = np.zeros((len(df), model.fc.out_features), dtype=np.float32)

    with torch.no_grad():

        # loop through each batch
        # indices identify which videos the predictions belong to
        for clips, indices in tqdm(loader, desc=f"Predicting {split}"):
            clips = clips.to(DEVICE, non_blocking=True)

            # forward pass and get logits for each error class
            logits = model(clips)
            
            # convert logits into probabilities
            batch_probabilities = logits.sigmoid().cpu().numpy()

            # store predictions in the correct rows
            probabilities[indices.numpy()] = batch_probabilities

    return probabilities


# Finds the best probability threshold for each of the 13 error labels
# This is based on validation performance

def find_best_thresholds(y_true, probabilities, labels):
    """
    Find an individual classification threshold for each CPR error.

    Tests the configured threshold range and selects the threshold
    that produces the highest F1 score for each label. Labels with
    no positive validation examples use the default threshold.

    Args:
        y_true (np.ndarray): Ground-truth binary labels.
        probabilities (np.ndarray): Predicted probabilities for
            each video and error category.
        labels (list): Names of the CPR error categories.

    Returns:
        np.ndarray: Optimized classification threshold for each label.
    """
    # probabilites has shape (number videos, 13)

    # best threshold for each label
    best_thresholds = []

    for i, label in enumerate(labels):
        
        # check if error shows up in the validation set
        if y_true[:, i].sum() == 0:
            # if it doesnt default to 0.5 as the prediction threshold
            best_thresholds.append(0.5)

            print(
                f"{label:<25} "
                "No positives in validation; using 0.50"
            )

            continue
        
        best_threshold = 0.5
        best_f1 = -1
        
        # test different thresholds
        for threshold in THRESHOLDS:

            # convert probabilities into binary predictions
            # 1 if probability is >= threshold, 0 if probability is < threshold
            predictions = (probabilities[:, i] >= threshold).astype(int)
            
            # calculate f1 score between actual validation labels and predicted labels
            score = f1_score(y_true[:, i], predictions, zero_division=0)

            # keep the best threshold giving the best f1 score
            if score > best_f1:
                best_f1 = score
                best_threshold = threshold

        # save it inside the list
        best_thresholds.append(best_threshold)

        print(
            f"{label:<25} "
            f"Threshold: {best_threshold:.2f} "
            f"| F1: {best_f1:.4f}"
        )

    # return the individual thresholds for every CPR error label
    return np.array(best_thresholds)


def validate_model(train, labels):
    """
    Train and evaluate the model using a group-based validation split.

    Splits the training data by recording group to prevent related
    recordings from appearing in both training and validation sets.
    Trains a model, evaluates default and optimized thresholds,
    calculates per-error F1 scores, and generates comparison plots.

    Args:
        train (pd.DataFrame): Complete training dataset.
        labels (list): Names of the CPR error label columns.

    Returns:
        np.ndarray: Optimized classification thresholds for each label.
    """
    # extract the recording groups
    groups = train[GROUP_COLUMN].to_numpy()

    # create one train/validation split and reserve 20% of groups for validation
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE)

    # generates the indices for the training and validation sets
    train_idx, val_idx = next(splitter.split(np.arange(len(train)), groups=groups)
    )

    # use the indices to create two separate DataFrames
    train_df = train.iloc[train_idx].reset_index(drop=True) # videos used to train the model
    val_df = train.iloc[val_idx].reset_index(drop=True) # videos used to validate the model

    # verifty there are unique recording groups in each split
    train_takes = set(groups[train_idx])
    val_takes = set(groups[val_idx])

    # assert that they are disjoint, we don't want data leakage into the validation set
    assert train_takes.isdisjoint(val_takes)

    # split information
    print("\nValidation split")
    print("----------------")
    print("Training videos:", len(train_df))
    print("Validation videos:", len(val_df))
    print("Training takes:", len(train_takes))
    print("Validation takes:", len(val_takes))

    # initialize a new model
    model, transform = create_model(len(labels))

    print("\nFine-tuning validation model...")
    
    # train the model on the training split
    model = train_model(model, train_df, val_df, labels, transform, EPOCHS)

    # predict on the validation set
    probabilities = predict_probabilities(model, val_df, "train", transform)

    # get the true validation labels
    y_true = val_df[labels].to_numpy(dtype=np.float32)

    # evaluate with default threshold
    default_predictions = (probabilities >= DEFAULT_THRESHOLD).astype(int)

    # calculates macro F1 across all 13 labels using default threshold
    default_f1 = f1_score(y_true, default_predictions, average="macro", zero_division=0)

    # calculate F1 score for each error using the default threshold
    default_per_error = []

    for i, label in enumerate(labels):
        f1 = f1_score(y_true[:, i], default_predictions[:, i], zero_division=0)

        default_per_error.append({"Error": label, "Default F1 (0.50)": f1})

    default_f1_df = pd.DataFrame(default_per_error)

    print("\nPer-Error F1 Scores (Default Threshold = 0.50)")
    print("----------------------------------------------")
    print(default_f1_df.to_string(index=False))

    default_f1_df.to_csv("part1_default_per_error_f1.csv", index=False)

    print(
        f"\nValidation macro-F1 (0.50): "
        f"{default_f1:.4f}"
    )

    # using optimized thresholds for comparison
    print("\nThreshold optimization")
    print("----------------------")
    
    # optimize thresholds
    thresholds = find_best_thresholds(y_true, probabilities, labels)

    threshold_results = pd.DataFrame({"label": labels, "optimized_threshold": thresholds})

    threshold_results.to_csv("part1_optimized_thresholds.csv", index=False)
    
    # evaluate with the optimized thresholds
    optimized_predictions = (probabilities >= thresholds).astype(int)

    # calculate F1 score for each of the 13 CPR errors
    per_error_f1 = []

    for i, label in enumerate(labels):
        f1 = f1_score(y_true[:, i], optimized_predictions[:, i], zero_division=0)

        per_error_f1.append({"Error": label, "F1 Score": f1})

    f1_df = pd.DataFrame(per_error_f1)

    # Combine default and optimized per-error F1 scores
    comparison_df = default_f1_df.merge(
        f1_df,
        on="Error"
    )

    comparison_df = comparison_df.rename(columns={"F1 Score": "Optimized F1"})

    # add a column to track improvement from default to optimized thresholds
    comparison_df["Improvement"] = (comparison_df["Optimized F1"] - comparison_df["Default F1 (0.50)"])

    print("\nDefault vs. Optimized Per-Error F1")
    print("----------------------------------")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv("part1_default_vs_optimized.csv", index=False)

    f1_df = f1_df.sort_values("F1 Score")

    print("\nPer-Error F1 Scores (Optimized Thresholds)")
    print("-------------------------------------------")
    print(f1_df.to_string(index=False))

    f1_df.to_csv("part1_per_error_f1.csv", index=False)

    # Display the three worst-performing errors
    print("\nThree Worst-Performing Errors")
    print("-----------------------------")
    print(f1_df.head(3).to_string(index=False))

    # calculates macro F1 across all 13 labels using the optimized thresholds
    optimized_f1 = f1_score(y_true, optimized_predictions, average="macro", zero_division=0)

    # plot comparison of default and optimized thresholds
    plt.figure(figsize=(7, 5))

    plt.bar(["Default (0.50)", "Optimized"], [default_f1, optimized_f1])

    plt.ylabel("Macro-F1")
    plt.title("Validation Macro-F1: Default vs. Optimized Thresholds")
    plt.ylim(0, 1)
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig("part1_threshold_comparison.png", dpi=300)
    plt.show()

    print("\nClassification Report (threshold 0.50)")
    print("---------------------------------------")

    # print performance metrics for each of the 13 error labels using default threshold
    print(classification_report(y_true, default_predictions, target_names=labels, zero_division=0))

    # macro F1 obtained using the optimized thresholds
    print(
        f"\nValidation macro-F1 (optimized): "
        f"{optimized_f1:.4f}"
    )

    print("\nClassification Report (optimized thresholds)")
    print("----------------------------------------------")

    print(classification_report(y_true, optimized_predictions, target_names=labels, zero_division=0))

    return thresholds


def create_submission(model, test, sample, labels, thresholds, transform):
    """
    Generate and save the final RGB model submission files.

    Predicts probabilities for the test videos and generates two
    submissions: one using a fixed threshold of 0.5 and another
    using individually optimized validation thresholds. Both files
    are checked against the official submission format.

    Args:
        model (torch.nn.Module): Final trained classification model.
        test (pd.DataFrame): Test video IDs.
        sample (pd.DataFrame): Official submission template.
        labels (list): CPR error label column names.
        thresholds (np.ndarray): Optimized threshold for each label.
        transform: Video preprocessing transformations.
    """

    # get test predictions 
    probabilities = predict_probabilities(model, test, "test", transform)

    # Experiment A: fixed threshold of 0.5
    default_predictions = (probabilities >= DEFAULT_THRESHOLD).astype(int)

    # copying the sample since the structure is correct
    default_submission = sample.copy()

    # fills the 13 error columns with the model's predictions
    default_submission[labels] = default_predictions

    # validate submission file
    check_submission(default_submission, sample)

    default_path = "submission_rgb_default.csv"

    # write the csv file
    default_submission.to_csv(default_path,index=False)

    print(f"\nSaved {default_path}")

    # Experiment B: individually optimized thresholds
    optimized_predictions = (probabilities >= thresholds).astype(int)

    # copying the sample since the structure is correct
    optimized_submission = sample.copy()

    # fills the 13 error columns with the model's predictions.
    optimized_submission[labels] = optimized_predictions

    # validate submission file
    check_submission(optimized_submission, sample)

    optimized_path = "submission_rgb_optimized.csv"

    # write the csv file.
    optimized_submission.to_csv(optimized_path, index=False)

    print(f"Saved {optimized_path}")

def main():
    """
    Sets random seeds, loads the dataset, performs group-based
    validation and threshold optimization, trains a final model
    using all available training data, and generates submission files.
    """
    
    # set the random seeds for reproducibility
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # set random seed for gpus if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    print("Device:", DEVICE)

    # load data
    train, test, sample, labels = load_data()

    # get optimized prediction thresholds using held-out group validation
    thresholds = validate_model(train, labels)

    print("\nInitializing final model...")

    # completely fresh R(2+1)D-18 model with pretrained Kinetics400 weights
    final_model, transform = create_model(len(labels))

    print("\nFine-tuning on all training videos...")

    # train on all available training videos
    final_model = train_model(final_model, train, None, labels, transform, EPOCHS)

    # generate both submissions
    print("\nGenerating final submissions...")

    create_submission(final_model, test, sample, labels, thresholds, transform)


if __name__ == "__main__":
    main()
