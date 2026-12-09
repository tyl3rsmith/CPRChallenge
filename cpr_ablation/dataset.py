#!/usr/bin/env python3

import os
import sys
import numpy as np

import torch
from torch.utils.data import Dataset

sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")

from cpr_data import video_file, load_video

# video preprocessing params
STRIDE = 4 # samples every fourth frame in the video
MAX_FRAMES = 16 # maximum number of frames passed into the model per video
VIDEO_SIZE = (171, 128) # spatial dimensions used when resizing video frames

from pathlib import Path

# challenge data
DATA_ROOT = Path("/projectnb/cs541/materials/cpr_challenge")

# 100-video subset used for parts 2 and 3
FLOW_POSE_ROOT = DATA_ROOT / "flow_pose_subset"

POSE_DIR = Path("/projectnb/cs541/students/tylerw1/cpr_project/cpr_ablation/pose_features")
FLOW_DIR = Path("/projectnb/cs541/students/tylerw1/cpr_project/cpr_ablation/flow_features")

from torchvision.models.video import R2Plus1D_18_Weights

weights = R2Plus1D_18_Weights.KINETICS400_V1
transform = weights.transforms()

import pandas as pd
from cpr_data import data_file

# load training metadata
train_df = pd.read_csv(data_file("train.csv"))

# label columns (exclude video_id and other metadata columns)
label_columns = [col for col in train_df.columns if col.startswith("e")]
assert len(label_columns) == 13

print("Training videos:", len(train_df))
print("Label columns:", label_columns)


class CPRDataset(Dataset):
    """
    Dataset class for loading CPR videos and their associated features.

    Each item contains:
        - RGB video frames
        - Optical flow features
        - Pose keypoints
        - CPR error labels or the sample index

    The optical flow and pose features are loaded from precomputed
    .npz files instead of being calculated every time a video is read.

    The use_flow and use_pose arguments allow individual modalities
    to be disabled when training or evaluating a model that does
    not use all three inputs.
    """

    def __init__(
        self,
        df,
        split,
        transform,
        pose_dir,
        flow_dir,
        labels=None,
        augment=None,
        use_flow=True,
        use_pose=True
    ):
        """
        Initialize the dataset with metadata and preprocessing settings.

        Args:
            df: DataFrame containing the video IDs and labels.
            split: Dataset split to load, such as "train" or "test".
            transform: Preprocessing transforms applied to RGB frames.
            pose_dir: Directory containing the saved pose features.
            flow_dir: Directory containing the saved optical flow features.
            labels: List of label column names. If None, the dataset
                    returns the sample index instead of a target.
            augment: Optional augmentation applied to the RGB frames.
            use_flow: Whether optical flow features should be loaded.
            use_pose: Whether pose features should be loaded.
        """

        self.df = df.reset_index(drop=True)
        self.split = split
        self.transform = transform
        self.pose_dir = pose_dir
        self.flow_dir = flow_dir
        self.labels = labels
        self.augment = augment
        self.use_flow = use_flow
        self.use_pose = use_pose

    def __len__(self):
        """
        Return the total number of videos in this dataset.

        PyTorch uses this method to determine the dataset size.
        """
        return len(self.df)

    def __getitem__(self, idx):
        """
        Load and preprocess one video and its associated features.

        Args:
            idx: Position of the video in the dataset.

        Returns:
            If labels are available:
                clip: Preprocessed RGB video tensor.
                flow: Optical flow tensor.
                pose: Pose keypoint tensor.
                target: CPR error label tensor.

            If labels are unavailable:
                clip, flow, pose, idx
        """
        
        # locate the data of the video
        row = self.df.iloc[idx]
        video_path = video_file(row.video_id, self.split)

        # use flow only when the model needs it
        if self.use_flow:
            flow_path = os.path.join(self.flow_dir, f"{row.video_id}.npz")

            with np.load(flow_path) as flow_data:
                flow = torch.tensor(flow_data["flow"], dtype=torch.float32)
        else:
            flow = torch.zeros(2, MAX_FRAMES - 1, VIDEO_SIZE[1], VIDEO_SIZE[0])

        # load pose only when the model needs it
        if self.use_pose:
            pose_path = os.path.join(self.pose_dir, f"{row.video_id}.npz")

            with np.load(pose_path) as pose_data:
                pose = torch.tensor(pose_data["keypoints"], dtype=torch.float32)
        else:
            pose = torch.zeros(MAX_FRAMES, 51)

        # load the video and sample frames using the configured stride
        clip = load_video(video_path, stride=STRIDE, max_frames=MAX_FRAMES, size=VIDEO_SIZE)

        # (T, H, W, C) -> (T, C, H, W) for pytorch compatability
        frames = torch.from_numpy(clip).permute(0, 3, 1, 2)

        # apply data augmentation if it was provided
        if self.augment is not None:
            frames = self.augment(frames)

        # preprocessing transforms
        clip = self.transform(frames)

        # return the video and its targets
        if self.labels is not None: # training time
            target = torch.tensor(ow[self.labels].to_numpy(dtype=np.float32), dtype=torch.float32)

            return clip, flow, pose, target

        # no labels when generating predictions, return the original sample index
        return clip, flow, pose, idx 


import random
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop

class VideoAugment:
    """
    Apply data augmentation to a sequence of video frames.

    The same augmentation parameters are applied to every frame
    in a video. This is important because applying different crops,
    flips, or color adjustments to individual frames could introduce
    artificial changes between consecutive frames.

    The augmentations used here are:
        - Random resized crop
        - Random horizontal flip
        - Random brightness adjustment
        - Random contrast adjustment
        - Random saturation adjustment

    These transformations provide some variation in the training data
    without changing the CPR action being performed.
    """

    def __call__(self, frames):
         """
        Apply the selected augmentations to a video.

        Args:
            frames: Video tensor with shape (T, C, H, W).

        Returns:
            Augmented video tensor with the same shape.
        """

        # frames shape: (T, C, H, W)
        _, _, height, width = frames.shape

        # sample one crop for the entire video
        i, j, h, w = RandomResizedCrop.get_params(frames[0], scale=(0.8, 1.0), ratio=(0.9, 1.1))

        # apply the selected crop to every frame and resize it back to the original height and width
        frames = torch.stack([TF.resized_crop(frame, i, j, h, w, size=[height, width]) for frame in frames])

        # same horizontal flip across every frame
        if random.random() < 0.5:
            frames = frames.flip(-1)

        # same color adjustments across every frame
        brightness = random.uniform(0.85, 1.15)
        contrast = random.uniform(0.85, 1.15)
        saturation = random.uniform(0.85, 1.15)

        # combine the transformed frames back into a single video tensor
        frames = torch.stack([TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(frame, brightness), contrast), saturation) for frame in frames])

        return frames


if __name__ == "__main__":
    dataset = CPRDataset(
        df=train_df,
        split="train",
        transform=transform,
        pose_dir=POSE_DIR,
        flow_dir=FLOW_DIR,
        labels=label_columns
    )

    rgb, flow, pose, target = dataset[0]

    print("RGB:", rgb.shape)
    print("Flow:", flow.shape)
    print("Pose:", pose.shape)
    print("Target:", target.shape)

    from models import MultimodalCPRModel

    model = MultimodalCPRModel(
        num_labels=13,
        use_flow=True,
        use_pose=True
    )

    output = model(
        rgb.unsqueeze(0),
        flow.unsqueeze(0),
        pose.unsqueeze(0)
    )

    print("Output:", output.shape)
