#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
import cv2


# path to directory containing the dataset used for optical flow reference
DATA_ROOT = Path("/projectnb/cs541/materials/cpr_challenge/flow_pose_subset")
OUTPUT_DIR = Path("cpr_flow/csv")


def load_rgb(path):
    """
    Load an RGB image and convert it into a PyTorch tensor.

    Args:
        path: Path to the RGB image file.

    Returns:
        PyTorch tensor with shape (C, H, W) and uint8 values.
    """

    # open the rgb image and convert to numpy array
    # (height, width, color channels)
    image = Image.open(path).convert("RGB")
    array = np.array(image, dtype=np.uint8)

    # rearrange to (color channels, height, width) to work with the model
    return torch.from_numpy(array).permute(2, 0, 1)

# RGB frames (ch0) are the original video images
# Grayscale flow X (ofch0) stores horizontal movement.
# Grayscale flow Y (ofch0) stores vertical movement.
# We decode X and Y into pixel displacements, so we can compare them with RAFT's predictions later

def load_reference_flow(flow_x_path, flow_y_path):
    """
    Load and decode the TV-L1 reference optical flow images.

    Reads the horizontal and vertical flow components from grayscale
    images and converts their pixel intensities into displacement
    values in the range [-20, 20] pixels.

    Args:
        flow_x_path: Path to the horizontal flow image.
        flow_y_path: Path to the vertical flow image.

    Returns:
        Tuple containing two NumPy arrays:
            - flow_x: Horizontal pixel displacement.
            - flow_y: Vertical pixel displacement.
    """
    
    # open the image in grey scale, so we have one motion value per pixel
    # each pixel's intensity represents its horizontal movement
    flow_x = np.array(Image.open(flow_x_path).convert("L"), dtype=np.float32)

    # open the image in grey scale
    # each pixel's intensity represents its vertical movement
    flow_y = np.array(Image.open(flow_y_path).convert("L"), dtype=np.float32)

    # decode the flow values from the grayscale range [0, 255] into pixel displacement values in the range [-20, 20]
    flow_x = (flow_x - 127.5) / 127.5 * 20.0
    flow_y = (flow_y - 127.5) / 127.5 * 20.0 

    return flow_x, flow_y


# Using the pretrained raft-large optical flow model from pytorch library

def load_model(device):
    """
    Load the pretrained RAFT-Large optical flow model.

    Initializes RAFT using the C_T_SKHT_V2 pretrained weights,
    moves the model to the specified device, and loads the
    corresponding preprocessing transformations.

    Args:
        device: Device used for inference, either a CUDA device
            or CPU.

    Returns:
        Tuple containing the evaluation-mode RAFT model and its
        preprocessing transformations.
    """
    weights = Raft_Large_Weights.C_T_SKHT_V2 # get the pretrained weights

    model = raft_large(weights=weights) # create the raft large nnet
    model = model.to(device) 
    model.eval() # set the model to eval mode

    transforms = weights.transforms() # preprocessing transformations associated with the pretrained weights

    return model, transforms


@torch.inference_mode() # disable any gradient calculations
def predict_flow(model, transforms, frame1, frame2, device):
    """
    Predict optical flow between two consecutive RGB frames using RAFT.

    Adds a batch dimension, applies the pretrained model's
    preprocessing transformations, and pads the frames so their
    dimensions are divisible by eight. Runs RAFT with 12 flow
    refinement updates, removes padding, and separates the
    horizontal and vertical flow components.

    Args:
        model: Loaded RAFT-Large model.
        transforms: Preprocessing transformations associated with
            the pretrained RAFT weights.
        frame1: First RGB frame as a PyTorch tensor.
        frame2: Second RGB frame as a PyTorch tensor.
        device: Device used for inference, either CUDA or CPU.

    Returns:
        Tuple containing two NumPy arrays at the original
        preprocessed image resolution:
            - flow_x: Predicted horizontal displacement.
            - flow_y: Predicted vertical displacement.
    """

    # add a dimension for batch at the beginnin, (C, H, W) -> (B, C, H, W)
    frame1 = frame1.unsqueeze(0).to(device)
    frame2 = frame2.unsqueeze(0).to(device)

    # apply the transformations associated with the pretrained RAFT weights
    frame1, frame2 = transforms(frame1, frame2)
    
    # height and width come from the last 2 values
    height, width = frame1.shape[-2:]

    # have to pad the image dimenions since RAFT requires dimensions divisible by 8
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8

    if pad_h or pad_w:
        # replicate padding: extends the image using the values at its edges
        frame1 = F.pad(frame1, (0, pad_w, 0, pad_h), mode="replicate")
        frame2 = F.pad(frame2, (0, pad_w, 0, pad_h), mode="replicate")

    # forward pass on RAFT using 12 iterative flow updates
    # estimates the displacement of pixels between frames
    predictions = model(frame1, frame2, num_flow_updates=12)

    # get the final prediction (2, height, width)
    flow = predictions[-1][0]

    # remove padding
    flow = flow[:, :height, :width]

    # separate horizontal and vertical movement
    flow_x = flow[0].cpu().numpy()
    flow_y = flow[1].cpu().numpy()

    return flow_x, flow_y


def calculate_photometric_error(frame1, frame2, flow_x, flow_y):
    """
    Calculate photometric reconstruction error using optical flow.

    Warps the second frame toward the first frame using the supplied
    optical flow, then calculates the mean absolute pixel difference
    over valid sampling locations and RGB channels.

    Args:
        frame1: Original first RGB frame as a tensor or NumPy array.
        frame2: Original second RGB frame as a tensor or NumPy array.
        flow_x: Horizontal optical flow displacement.
        flow_y: Vertical optical flow displacement.

    Returns:
        Mean absolute pixel difference between the first frame
        and the warped second frame over valid pixels.
    """

    # convert pytorch tensors into numpy arrays if neccessary
    frame1 = frame1.cpu().numpy() if torch.is_tensor(frame1) else frame1
    frame2 = frame2.cpu().numpy() if torch.is_tensor(frame2) else frame2

    # convert images from (C, H, W) to (H, W, C)
    if frame1.ndim == 3 and frame1.shape[0] == 3:
        frame1 = np.transpose(frame1, (1, 2, 0))
        frame2 = np.transpose(frame2, (1, 2, 0))
    
    # floating point pixel values
    frame1 = frame1.astype(np.float32)
    frame2 = frame2.astype(np.float32)

    # image height and width
    height, width = frame1.shape[:2]

    # create a coordinate grid for every pixel
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))

    # calculate where to sample frame2 for each pixel in frame1
    map_x = grid_x + flow_x.astype(np.float32)
    map_y = grid_y + flow_y.astype(np.float32)

    # warp frame2 toward frame1 using the optical flow.
    warped_frame2 = cv2.remap(frame2, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # only evaluate pixels whose sampling coordinates are inside frame2
    valid = (
        (map_x >= 0) & (map_x <= width - 1) &
        (map_y >= 0) & (map_y <= height - 1)
    )

    # calculate the absolute pixel difference
    difference = np.abs(frame1 - warped_frame2)

    # average the difference over valid pixels and RGB channels
    photometric_error = difference[valid].mean()

    return photometric_error


def evaluate_recording(recording_dir, channel, model, transforms, device, max_pairs=None):
    """
    Evaluate RAFT optical flow against TV-L1 reference flow for one recording.

    Loads consecutive RGB frame pairs and their corresponding
    horizontal and vertical reference flow images. Predicts optical
    flow using RAFT, calculates flow estimation errors and
    photometric reconstruction errors, and aggregates the metrics
    across all evaluated pixels and frame pairs.

    Args:
        recording_dir: Directory containing the recording's RGB
            and optical flow channel directories.
        channel: Camera channel to evaluate, such as ch0, ch1, or ch2.
        model: Loaded RAFT-Large model.
        transforms: Preprocessing transformations for RAFT.
        device: Device used for inference, either CUDA or CPU.
        max_pairs: Optional maximum number of consecutive frame
            pairs to evaluate. If None, evaluates all available pairs.

    Returns:
        Dictionary containing the recording path, number of evaluated
        pairs, MAE-X, MAE-Y, EPE, outlier rate, RMSE, and photometric
        errors for RAFT and TV-L1. Returns None if the required
        directories or sufficient RGB frames are unavailable.
    """

    # Find directories containing rgb and flow data
    rgb_dir = recording_dir / channel
    flow_dir = recording_dir / f"of{channel}"

    # Verify both directories exist, if not the recording can't be evaluated
    if not rgb_dir.is_dir() or not flow_dir.is_dir():
        return None

    # Finds all RBG files
    rgb_files = sorted(rgb_dir.glob("*.jpg")) # jpg files sorted by name

    # Finds the horizontal and vertical reference flow images.
    flow_x_files = sorted(flow_dir.glob("flow_x_*.jpg")) # jpg files sorted by file name
    flow_y_files = sorted(flow_dir.glob("flow_y_*.jpg"))

    # Verify that at least two RGB frames are found
    # at least 2 are needed in order to calculate optical flow
    if len(rgb_files) < 2:
        return None

    # Expected number of consecutive frame pairs
    expected_pairs = len(rgb_files) - 1

    # Checks that the number of x flow files matches the expected number of pairs
    if len(flow_x_files) != expected_pairs:
        raise ValueError(
            f"{recording_dir}: expected {expected_pairs} flow_x files, "
            f"found {len(flow_x_files)}"
        )

    # Checks that the number of y flow files matches the expected number of pairs
    if len(flow_y_files) != expected_pairs:
        raise ValueError(
            f"{recording_dir}: expected {expected_pairs} flow_y files, "
            f"found {len(flow_y_files)}"
        )
    
    # Default: evaluates every pair.
    # If we provide --max-pairs, no more than --max-pairs pairs are evaluated.

    num_pairs = expected_pairs

    if max_pairs is not None:
        num_pairs = min(num_pairs, max_pairs)

    print(
        f"\nEvaluating {recording_dir.name}: "
        f"{num_pairs} of {expected_pairs} pairs"
    )

    # track metrics
    sum_abs_x = 0.0
    sum_abs_y = 0.0
    sum_squared_components = 0.0
    sum_epe = 0.0
    total_pixels = 0
    outlier_pixels = 0
    total_photo_raft = 0.0
    total_photo_reference = 0.0

    # process consecutive frame pairs from a recording
    for k in range(num_pairs):

        # pair k corresponds to sorted RGB frames k and k + 1
        frame1 = load_rgb(rgb_files[k])
        frame2 = load_rgb(rgb_files[k + 1])

        # predicted optical flow from frame1 to frame2 using RAFT
        pred_x, pred_y = predict_flow(model, transforms, frame1, frame2, device)

        # clip flow to ±20 px first, because the reference saturates there
        clipped_x = np.clip(pred_x, -20.0, 20.0)
        clipped_y = np.clip(pred_y, -20.0, 20.0)
        
        # loading the reference optical flow for comparison
        ref_x, ref_y = load_reference_flow(flow_x_files[k], flow_y_files[k])

        if pred_x.shape != ref_x.shape:
            raise ValueError(
                f"Dimension mismatch: prediction {pred_x.shape}, "
                f"reference {ref_x.shape}"
            )

        # calculate photometric error using RAFT's predictions
        photo_raft = calculate_photometric_error(frame1, frame2, pred_x, pred_y)

        # calculate photometric error using TV-L1 reference flow
        photo_reference = calculate_photometric_error(frame1, frame2, ref_x, ref_y)

        # difference in the predicition and reference
        error_x = clipped_x - ref_x
        error_y = clipped_y - ref_y

        # EPE (endpoint error): the distance in pixels between your flow vector and the reference vector
        epe = np.sqrt(error_x ** 2 + error_y ** 2)
        outlier_pixels += np.sum(epe > 3.0)

        sum_abs_x += np.abs(error_x).sum() # MAE of X
        sum_abs_y += np.abs(error_y).sum() # MAE of Y

        sum_squared_components += (error_x ** 2 + error_y ** 2).sum() # RMSE

        # update metrics
        sum_epe += epe.sum()

        total_pixels += error_x.size

        total_photo_raft += photo_raft
        total_photo_reference += photo_reference

        if (k + 1) % 10 == 0:
            print(f"  Processed {k + 1}/{num_pairs} pairs")

    results = {
        "recording": str(recording_dir),
        "pairs": num_pairs,
        "MAE_X": sum_abs_x / total_pixels,
        "MAE_Y": sum_abs_y / total_pixels,
        "EPE": sum_epe / total_pixels,
        "Outlier Rate": (outlier_pixels / total_pixels) * 100,
        "RMSE": np.sqrt(sum_squared_components / total_pixels),
        "RAFT Photometric Error": total_photo_raft / num_pairs,
        "TV-L1 Photometric Error": total_photo_reference / num_pairs
    }

    print(
        f"  EPE: {results['EPE']:.4f} | "
        f"MAE-X: {results['MAE_X']:.4f} | "
        f"MAE-Y: {results['MAE_Y']:.4f} | "
        f"RMSE: {results['RMSE']:.4f} | "
        f"Outliers: {results['Outlier Rate']:.2f}% | "
        f"RAFT Photo: {results['RAFT Photometric Error']:.4f} | "
        f"TV-L1 Photo: {results['TV-L1 Photometric Error']:.4f}"
    )

    return results


def main():
    """
    Run the optical flow evaluation across the dataset.

    Parses optional command-line arguments, selects the computation
    device, loads the pretrained RAFT model, and identifies the
    recordings and camera channels to evaluate.

    Evaluates each recording, saves per-recording metrics to a CSV
    file, and calculates overall metrics weighted by the number
    of frame pairs.
    """

    # set up command line arguments
    parser = argparse.ArgumentParser()
    
    # lets you limit how many consecutive frame pairs you evaluate per recording
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Maximum number of pairs per recording"
    )

    # lets you choose one specific recording.
    parser.add_argument(
        "--recording",
        type=str,
        default=None,
        help="Evaluate one recording, e.g. CPR_Dataset_S0/C00_S0/r02"
    )

    # read the arguments provided in the terminal
    args = parser.parse_args()

    # create the output directory
    OUTPUT_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # load RAFT
    model, transforms = load_model(device)

    # get recordings to evaluate
    if args.recording: # specified in the command line
        recording_dir = DATA_ROOT / args.recording

        recording_items = [
            (recording_dir, channel)
            for channel in ["ch0", "ch1", "ch2"]
            if (recording_dir / channel).is_dir()
        ]

    else: # gather all available recordings

        recording_items = sorted(
            (path.parent, path.name)
            for channel in ["ch0", "ch1", "ch2"]
            for path in DATA_ROOT.rglob(channel)
            if path.is_dir()
        )

    print("Recordings found:", len(recording_items))
    
    # Make sure all 100 recordings were found
    if not args.recording and len(recording_items) != 100:
        raise RuntimeError(f"Expected 100 recordings, found {len(recording_items)}")

    results = []

    # evaluate each recording
    for recording_dir, channel in recording_items:

        result = evaluate_recording(recording_dir, channel, model, transforms, device, args.max_pairs)

        if result is not None: # only add successfully evaluated recordings to the results output
            results.append(result)

    if not results:
        raise RuntimeError("No recordings were evaluated.")

    # save results in a csv file
    output_file = OUTPUT_DIR / "raft_metrics.csv"

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "recording",
                "pairs",
                "MAE_X",
                "MAE_Y",
                "EPE",
                "Outlier Rate",
                "RMSE",
                "RAFT Photometric Error",
                "TV-L1 Photometric Error"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # Aggregate metrics weighted by the number of pixels
    total_pairs = sum(r["pairs"] for r in results)

    print("\n========== FINAL RESULTS ==========")
    print("Recordings evaluated:", len(results))
    print("Flow pairs evaluated:", total_pairs)

    for metric in [
        "MAE_X",
        "MAE_Y",
        "EPE",
        "Outlier Rate",
        "RMSE",
        "RAFT Photometric Error",
        "TV-L1 Photometric Error"
    ]:
        average = np.average([r[metric] for r in results], weights=[r["pairs"] for r in results])
        print(f"{metric}: {average:.4f}")

    print("\nSaved results to:", output_file)


if __name__ == "__main__":
    main()
