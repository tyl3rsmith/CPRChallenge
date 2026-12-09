#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from torchvision.models.optical_flow import (raft_large, Raft_Large_Weights)

sys.path.insert(0, "/projectnb/cs541/materials/cpr_challenge/starter")
from cpr_data import data_file, video_file, load_video

# hyperparameters
STRIDE = 4
MAX_FRAMES = 16
VIDEO_SIZE = (171, 128)
FLOW_CLIP = 20.0


def load_model(device):
    """
    Load the pretrained model onto the device.
    """

    # get pretrained weights
    weights = Raft_Large_Weights.C_T_SKHT_V2
    
    model = raft_large(weights=weights) # create the model
    model = model.to(device) # load it onto the device
    model.eval() # set to eval mode

    transforms = weights.transforms() # apply pre-processing transforms

    return model, transforms


@torch.inference_mode()
def predict_flow(model, transforms, frame1, frame2, device):
    """
    Predict optical flow from frame1 to frame2.

    Input frames:
        (C, H, W), uint8

    Returns:
        (2, H, W), float32
    """

    frame1 = frame1.unsqueeze(0).to(device)
    frame2 = frame2.unsqueeze(0).to(device)

    # apply the pretrained transformations
    frame1, frame2 = transforms(frame1, frame2)

    height, width = frame1.shape[-2:]

    # RAFT requires spatial dimensions divisible by 8
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8

    # pad if needed
    if pad_h or pad_w:
        frame1 = F.pad(frame1, (0, pad_w, 0, pad_h), mode="replicate")
        frame2 = F.pad(frame2, (0, pad_w, 0, pad_h), mode="replicate")

    # forward pass
    predictions = model(frame1, frame2, num_flow_updates=12)

    flow = predictions[-1][0]

    # remove padding
    flow = flow[:, :height, :width]

    return flow.cpu().numpy().astype(np.float32)


def extract_video_flow(model, transforms, video_id, device):
    """
    Extract flow between consecutive sampled RGB frames.

    Returns:
        (2, 15, 128, 171)
    """

    # find the video and load it
    video_path = video_file(video_id, "test")
    frames = load_video(video_path, stride=STRIDE, max_frames=MAX_FRAMES, size=VIDEO_SIZE)

    if len(frames) != MAX_FRAMES:
        raise ValueError(
            f"{video_id}: expected {MAX_FRAMES} frames, "
            f"but load_video returned {len(frames)}"
        )

    # Convert RGB frames from (T, H, W, C) to (T, C, H, W)
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

    flow_fields = []

    # predict flow between consecutive sampled frames
    for i in range(MAX_FRAMES - 1):

        frame1 = frames[i]
        frame2 = frames[i + 1]

        flow = predict_flow(model, transforms, frame1, frame2, device)

        flow_fields.append(flow)

    # (15, 2, H, W)
    flow_fields = np.stack(flow_fields)

    # normalize the two flow components
    # applying clipping to keep large motion values bounded
    flow_fields = np.clip(flow_fields, -FLOW_CLIP, FLOW_CLIP) / FLOW_CLIP

    # (15, 2, H, W) to (2, 15, H, W)
    flow_fields = np.transpose(flow_fields, (1, 0, 2, 3))

    return flow_fields.astype(np.float32)


def main():
    # set up cli args so we can change the code without modifying it.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        default=None,
        help="Optional path to RAFT weights"
    )

    parser.add_argument(
        "--output-dir",
        default=str(
            Path(__file__).resolve().parent / "flow_features"
        )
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

    # load training video ids
    test_df = pd.read_csv(data_file("sample_submission.csv"))

    if args.limit is not None:
        test_df = test_df.head(args.limit)

    print("Test videos:", len(test_df))
    print("Output directory:", output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # load pretrained RAFT
    if args.weights:
        weights = Raft_Large_Weights.C_T_SKHT_V2
        model = raft_large(weights=None)
        model.load_state_dict(torch.load(args.weights, map_location=device)) # load saved model
        transforms = weights.transforms() # preprocessing transforms
        model = model.to(device) # move model to device
        model.eval() # set to eval mode
    else:
        model, transforms = load_model(device)

    successful = 0
    skipped = 0
    failed = 0

    for i, video_id in enumerate(test_df["video_id"], start=1):

        output_path = output_dir / f"{video_id}.npz"

        # skip files that have already been extracted
        if output_path.exists() and not args.overwrite:
            try:
                with np.load(output_path) as data:
                    valid = (data["flow"].shape == (2, MAX_FRAMES - 1, VIDEO_SIZE[1], VIDEO_SIZE[0]))

                if valid:
                    skipped += 1
                    continue

            except Exception:
                pass

        try:
            flow = extract_video_flow(model, transforms, video_id, device)
            np.savez_compressed(output_path, flow=flow)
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
