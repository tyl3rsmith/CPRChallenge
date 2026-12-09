#!/usr/bin/env python3

import torch
import torch.nn as nn

from torchvision.models.video import (r2plus1d_18, R2Plus1D_18_Weights)


class RGBEncoder(nn.Module):
    """
    Extract spatiotemporal features from RGB video frames.

    Uses the R(2+1)D-18 architecture pretrained on the Kinetics-400
    dataset. The original classification layer is removed because
    the model is being used as a feature extractor for CPR videos.

    The backbone is frozen initially, with the final residual block
    left trainable for fine-tuning.

    Args:
        num_labels (int): Number of CPR labels. Retained as an
            initialization argument for consistency with the model.
        use_flow (bool): Whether optical flow is enabled.
        use_pose (bool): Whether pose features are enabled.
        pretrained (bool): Whether to load pretrained Kinetics-400 weights.
    """

    def __init__(self, num_labels=13, use_flow=False, use_pose=False, pretrained=True):

        super().__init__()

        # load pretrained weights when requested
        weights = (R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)

        # create the r2plus1d_18 backbone
        self.backbone = r2plus1d_18(weights=weights)

        # remove the original classifier.
        self.backbone.fc = nn.Identity()

        # freeze the backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # keep layer4 trainable
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        self.feature_dim = 512

    def forward(self, x):
        """
        Extract features from an RGB video batch.

        Args:
            x (torch.Tensor): RGB video input with shape
                (batch_size, channels, frames, height, width).

        Returns:
            torch.Tensor: Extracted RGB features with shape
                (batch_size, 512).
        """

        features = self.backbone(x)

        return features


class FlowEncoder(nn.Module):
    """
    Extract features from optical flow inputs using 3D convolutions.

    Optical flow represents the movement between consecutive frames.
    This encoder uses Conv3D layers to learn spatial and temporal
    patterns from the horizontal and vertical flow components.

    The final feature map is reduced to a single value per channel
    using adaptive average pooling, then projected into a smaller
    feature vector.

    Args:
        output_dim (int): Number of features produced by the encoder.
    """

    def __init__(self, output_dim=128):

        super().__init__()

        # using 3D convolutions because optical flow contains spatial and temporal information
        self.encoder = nn.Sequential(

            # two channels: horizontal and vertical flow
            nn.Conv3d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),

            # reduce spatial dimensions, keep the frame dimension
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),

            # reduce the temporal and spatial dimensions
            nn.MaxPool3d(kernel_size=(2, 2, 2)),

            # increase the number of feature channels
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),

            # reduce the remaining feature map to one value per channel
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )

        # project the extracted features into the output dim
        self.fc = nn.Linear(128, output_dim)

        self.output_dim = output_dim

    def forward(self, x):
        """
        Extract a feature vector from an optical flow batch.

        Args:
            x (torch.Tensor): Optical flow input with shape
                (batch_size, 2, frames, height, width).

        Returns:
            torch.Tensor: Flow features with shape
                (batch_size, output_dim).
        """

        # extract spatial and temporal features using the 3D cnn
        features = self.encoder(x)

        # feature vector for each video
        features = torch.flatten(features, 1)

        # project the features to the output dim
        features = self.fc(features)

        return features


class PoseEncoder(nn.Module):
    """
    Extract features from pose keypoints using a fully connected network.

    Each frame contains pose information represented by keypoint
    coordinates. The network processes each frame independently
    using fully connected layers.

    Dropout is used between layers to help reduce overfitting.
    After processing the frames, their features are averaged to
    produce one feature vector for the entire video.

    Args:
        input_dim (int): Number of pose values per frame.
        hidden_dim (int): Number of neurons in the hidden layers.
        output_dim (int): Number of features produced by the encoder.
    """

    def __init__(self, input_dim=51, hidden_dim=128, output_dim=128):

        super().__init__()

        # process the pose keypoints from each frame
        self.encoder = nn.Sequential(

            # fc layer 1
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            # fc layer 2
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            # pose feature vector
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

        self.output_dim = output_dim

    def forward(self, x):
        """
        Extract and aggregate pose features across video frames.

        Args:
            x (torch.Tensor): Pose input with shape
                (batch_size, frames, input_dim).

        Returns:
            torch.Tensor: Aggregated pose features with shape
                (batch_size, output_dim).
        """

        # forward pass
        features = self.encoder(x)

        # average the features across all frames and get a feature vector for the entire video
        features = features.mean(dim=1)

        return features


class MultimodalCPRModel(nn.Module):
    """
    Combine RGB, optical flow, and pose features for CPR classification.

    RGB is always enabled. Optical flow and pose encoders are only
    created when their corresponding options are enabled.

    The feature vectors from the active encoders are concatenated
    and passed through a final classification layer.

    Args:
        num_labels (int): Number of CPR error labels to predict.
        use_flow (bool): Whether to include optical flow features.
        use_pose (bool): Whether to include pose features.
        pretrained (bool): Whether to load pretrained RGB weights.
    """

    def __init__(self, num_labels=13, use_flow=False, use_pose=False, pretrained=True):

        super().__init__()

        # store which input modalities are enabled
        self.use_flow = use_flow
        self.use_pose = use_pose

        # rgb is always enabled as the main encoder
        self.rgb_encoder = RGBEncoder(pretrained=pretrained)

        # create the flow encoder only when flow is enabled
        if self.use_flow:
            self.flow_encoder = FlowEncoder()

        # create the pose encoder only when pose is enabled
        if self.use_pose:
            self.pose_encoder = PoseEncoder()

        # 512 features produced by the rgb encoder
        combined_dim = 512

        # adding the output dimensions of any additional encoders
        if self.use_flow:
            combined_dim += 128

        if self.use_pose:
            combined_dim += 128

        # give the concatenated feature vector to the classifier
        # classifier will make predictions and we get the logits
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(combined_dim, num_labels),
        )

    def forward(self, rgb, flow=None, pose=None):
        """
        Run the enabled encoders and predict the CPR error labels.

        RGB features are always extracted. If flow or pose is enabled,
        the corresponding input must also be provided.

        All active feature vectors are concatenated before being
        passed to the final classifier.

        Args:
            rgb (torch.Tensor): RGB video batch.
            flow (torch.Tensor, optional): Optical flow batch.
            pose (torch.Tensor, optional): Pose keypoint batch.

        Returns:
            torch.Tensor: Raw prediction logits with shape
                (batch_size, num_labels).

        Raises:
            ValueError: If an enabled modality does not receive input.
        """

        # rgb feature vector
        rgb_features = self.rgb_encoder(rgb)

        # init the combined feature list with rgb features
        features = [rgb_features]

        # get flow features when flow is enabled.
        if self.use_flow:
            if flow is None:
                raise ValueError("Flow input is required.")

            flow_features = self.flow_encoder(flow)

            # add flow features to the combined feature list
            features.append(flow_features)

        # get pose features when pose is enabled
        if self.use_pose:
            if pose is None:
                raise ValueError("Pose input is required.")

            pose_features = self.pose_encoder(pose)

            # add pose features to the combined feature list
            features.append(pose_features)

        # concatenate the features from all enabled modalities
        combined_features = torch.cat(features, dim=1)

        # run this combined feature vector through the classifier and get the logits
        logits = self.classifier(combined_features)

        return logits


if __name__ == "__main__":
    """
    Run a small test to verify that the multimodal model can
    process RGB, optical flow, and pose inputs together.
    """

    model = MultimodalCPRModel(num_labels=13, use_flow=True, use_pose=True)

    rgb = torch.randn(2, 3, 16, 128, 171)
    flow = torch.randn(2, 2, 15, 128, 171)
    pose = torch.randn(2, 16, 51)
    output = model(rgb, flow, pose)
    print("Output shape:", output.shape)
