#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")
from cpr_data import data_file, video_file, load_video


# hyperparameters
STRIDE = 4
MAX_FRAMES = 16
VIDEO_SIZE = (171, 128)


def box_iou(box1, box2):
    """Calculate intersection over union for two bounding boxes."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def select_person(boxes, previous_box=None):
    """
    Select a person.

    First frame: choose the largest detected person.
    Later frames: prefer the person with the greatest overlap
    with the previous selected bounding box. If there is no
    overlap, choose the closest bounding-box center.
    """

    if len(boxes) == 0:
        return None

    if previous_box is None:
        areas = [
            max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            for box in boxes
        ]
        return int(np.argmax(areas))

    ious = [box_iou(previous_box, box) for box in boxes]

    if max(ious) > 0:
        return int(np.argmax(ious))

    # No overlap: use the nearest bounding-box center
    previous_center = np.array([
        (previous_box[0] + previous_box[2]) / 2,
        (previous_box[1] + previous_box[3]) / 2
    ])

    distances = []

    for box in boxes:
        center = np.array([
            (box[0] + box[2]) / 2,
            (box[1] + box[3]) / 2
        ])
        distances.append(np.linalg.norm(center - previous_center))

    return int(np.argmin(distances))


def extract_video_pose(model, video_id):
    """Extract 16 frames of YOLO COCO-17 pose features."""

    # Load the same sampled frames used by the RGB dataset
    video_path = video_file(video_id, "test")

    frames = load_video(
        video_path,
        stride=STRIDE,
        max_frames=MAX_FRAMES,
        size=VIDEO_SIZE
    )

    if len(frames) != MAX_FRAMES:
        raise ValueError(
            f"{video_id}: expected {MAX_FRAMES} frames, "
            f"but load_video returned {len(frames)}"
        )

    height, width = frames.shape[1:3]

    # PIL images preserve RGB channel order for YOLO
    images = [
        Image.fromarray(frame.astype(np.uint8))
        for frame in frames
    ]

    # Run pose estimation on all sampled frames
    device = 0 if torch.cuda.is_available() else "cpu"

    results = model.predict(
        source=images,
        device=device,
        verbose=False
    )

    frame_features = []
    previous_box = None

    for result in results:

        # No person detected
        if (
            result.boxes is None
            or result.keypoints is None
            or len(result.boxes) == 0
        ):
            frame_features.append(
                np.zeros((17, 3), dtype=np.float32)
            )
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy()

        if result.keypoints.conf is not None:
            confidences = result.keypoints.conf.cpu().numpy()
        else:
            confidences = np.ones((len(boxes), 17), dtype=np.float32)

        # Select the same person across consecutive frames
        person_idx = select_person(boxes, previous_box)

        selected_box = boxes[person_idx]
        selected_keypoints = keypoints[person_idx]
        selected_confidence = confidences[person_idx]

        previous_box = selected_box.copy()

        # Normalize coordinates to [0, 1]
        normalized_x = selected_keypoints[:, 0] / width
        normalized_y = selected_keypoints[:, 1] / height

        normalized_x = np.clip(normalized_x, 0, 1)
        normalized_y = np.clip(normalized_y, 0, 1)

        selected_confidence = np.clip(
            selected_confidence, 0, 1
        )

        # Combine x, y, confidence into (17, 3)
        features = np.stack(
            [
                normalized_x,
                normalized_y,
                selected_confidence
            ],
            axis=1
        )

        frame_features.append(features.astype(np.float32))

    # (16, 17, 3) -> (16, 51)
    return np.stack(frame_features).reshape(MAX_FRAMES, 51)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        default="checkpoints/yolo26n-pose.pt"
        help="Optional path to YOLO weights"
    )

    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "pose_features")
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of videos to process for testing"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load training video IDs
    test_df = pd.read_csv(data_file("sample_submission.csv"))

    if args.limit is not None:
        test_df = test_df.head(args.limit)

    print("Test videos:", len(test_df))
    print("Output directory:", output_dir)

    # Load pretrained YOLO pose model
    model = YOLO(args.weights)

    successful = 0
    skipped = 0
    failed = 0

    for i, video_id in enumerate(test_df["video_id"], start=1):

        output_path = output_dir / f"{video_id}.npz"

        # Skip already extracted files
        if output_path.exists() and not args.overwrite:
            try:
                with np.load(output_path) as data:
                    valid = data["keypoints"].shape == (MAX_FRAMES, 51)

                if valid:
                    skipped += 1
                    continue
            except Exception:
                pass

        try:
            features = extract_video_pose(model, video_id)

            np.savez_compressed(
                output_path,
                keypoints=features
            )

            successful += 1

        except Exception as e:
            failed += 1
            print(f"\nFailed: {video_id}: {e}")

        if i % 10 == 0 or i == len(test_df):
            print(
                f"Progress: {i}/{len(test_df)} | "
                f"Created: {successful} | "
                f"Skipped: {skipped} | "
                f"Failed: {failed}",
                flush=True
            )

    print("\n========== EXTRACTION COMPLETE ==========")
    print("Created:", successful)
    print("Skipped:", skipped)
    print("Failed:", failed)


if __name__ == "__main__":
    main()
