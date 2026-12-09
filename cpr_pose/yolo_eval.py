#!/usr/bin/env python3

import csv
import numpy as np
import pickle
from pathlib import Path

import torch
from ultralytics import YOLO

# path to directory containing the dataset used for pose evaluation
DATA_ROOT = Path("/projectnb/cs541/materials/cpr_challenge/flow_pose_subset")

def calculate_iou(box1, box2):
    """
    Calculate the intersection over union (IoU) between two bounding boxes.

    Args:
        box1: First bounding box in [x1, y1, x2, y2] format.
        box2: Second bounding box in [x1, y1, x2, y2] format.

    Returns:
        IoU score between 0.0 and 1.0. Returns 0.0 if the union is zero.
    """

    # finds the coordinates of the intersection between the two boxes
    # max selects the leftmost valid starting coordinate
    # min() selects the rightmost valid ending coordinate
    # determines the rectangle where both boxes overlap.

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # calculate the intersection area
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # area of each individual bounding box
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    # total area covered by both boxes
    union = area1 + area2 - intersection

    # Final IoU score, 0.0 if union is 0 to prevent division by 0
    return intersection / union if union > 0 else 0.0



def match_person(reference_keypoints, reference_scores, result):
    """
    Match a YOLO person detection to the reference person using bounding-box IoU.

    The reference bounding box is estimated from keypoints with confidence
    greater than 0.2. The YOLO detection with the highest IoU is selected.

    Args:
        reference_keypoints: Reference keypoint coordinates with shape (17, 2).
        reference_scores: Confidence scores for the 17 reference keypoints.
        result: YOLO prediction result containing bounding boxes and keypoints.

    Returns:
        NumPy array of predicted keypoint coordinates with shape (17, 2),
        or None if no suitable detection is found.
    """

    # make sure bounding boxes around people were detected
    # if no people were detected, there is nothing to match
    if result.boxes is None or len(result.boxes) == 0:
        return None
    
    # boolean array identifying valid reference keypoints
    # use confident reference keypoints to estimate the person's bounding box
    valid = ((reference_scores > 0.2) & np.isfinite(reference_keypoints).all(axis=1))

    # Make sure at least one valid reference keypoint is present
    if not np.any(valid):
        return None

    # Keep only the valid reference points.
    points = reference_keypoints[valid]

    # Bounding box around the valid refrence keypoints.
    reference_box = [
        points[:, 0].min(),
        points[:, 1].min(),
        points[:, 0].max(),
        points[:, 1].max()
    ]

    # get YOLO bounding boxes
    yolo_boxes = result.boxes.xyxy.cpu().numpy()

    # iou between the reference bounding box and every YOLO detection.
    ious = [calculate_iou(reference_box, box) for box in yolo_boxes]

    best_index = int(np.argmax(ious)) # index of the highest IoU score

    # if the best detection has no overlap with the reference bounding box -> no match
    if ious[best_index] <= 0:
        return None

    # 17 predicted keypoint coordinate pairs associated with the selected YOLO detection
    return result.keypoints.xy[best_index].cpu().numpy()


def calculate_metrics(reference_keypoints, predicted_keypoints, reference_scores):
    """
    Calculate pose estimation metrics for a single frame.

    Only evaluates reference keypoints with confidence greater than 0.2
    and finite, positive predicted coordinates.

    Calculates mean absolute error (MAE), mean Euclidean keypoint distance,
    and Percentage of Correct Keypoints (PCK) using a threshold equal to
    20% of the reference bounding-box diagonal.

    Args:
        reference_keypoints: Reference keypoint coordinates with shape (17, 2).
        predicted_keypoints: Predicted keypoint coordinates with shape (17, 2).
        reference_scores: Confidence scores for the 17 reference keypoints.

    Returns:
        Dictionary containing MAE, Mean Distance, PCK@0.2, and the number
        of evaluated keypoints. Returns None if no valid keypoints exist.
    """

    # Identifying which keypoints should be evaluated.
    valid = (
        (reference_scores > 0.2) & # reference confidence must be greater than 0.2
        np.isfinite(reference_keypoints).all(axis=1) & # reference x and y coords must be finite
        np.isfinite(predicted_keypoints).all(axis=1) & # predicted x and y coords must be finite
        (predicted_keypoints[:, 0] > 0) & # predicted x coord must be positive
        (predicted_keypoints[:, 1] > 0) # predicted y coord must be positive
    )

    # No valid keypoimts, hence nothing to evaluate.
    if not np.any(valid):
        return None

    # Filter, so the arrays contain only valid keypoints.
    reference = reference_keypoints[valid]
    predicted = predicted_keypoints[valid]

    # Calculate absolute coordinate differences.
    differences = np.abs(reference - predicted)

    # Calculate MAE
    mae = differences.mean()

    # Calculate Euclidean Distance, for each keypoint.
    distances = np.linalg.norm(reference - predicted, axis=1)

    # Compute Average Distance.
    mean_distance = distances.mean()

    # Calculating PCK@0.2

    # Calculate reference person's bounding-box diagonal
    width = reference[:, 0].max() - reference[:, 0].min() # width of the bounding box surrounding the valid reference keypoints
    height = reference[:, 1].max() - reference[:, 1].min() # height of the bounding box surrounding the valid reference keypoints

    # Diagonal of that bounding box (pythagoream thm).
    diagonal = np.sqrt(width ** 2 + height ** 2)

    # Threshold: 20% of the reference bounding-box diagonal.
    threshold = 0.2 * diagonal

    # Percentage of the predicted keypoints that are within the acceptable distance.
    pck = np.mean(distances <= threshold) * 100

    return {
        "MAE": mae,
        "Mean Distance": mean_distance,
        "PCK@0.2": pck,
        "Keypoints Evaluated": len(distances)
    }


def evaluate_recording(entry, model, device):
    """
    Evaluate YOLO pose predictions against reference keypoints for one recording.

    Loads the recording's image frames, matches YOLO detections to the
    reference person, and calculates pose estimation metrics for each frame.
    Aggregates metrics weighted by the number of valid keypoints.

    Args:
        entry: Dictionary containing the recording's frame directory,
            reference keypoints, and reference confidence scores.
        model: Loaded Ultralytics YOLO pose model.
        device: Device used for inference, either a CUDA device index or "cpu".

    Returns:
        Dictionary containing recording information, frame counts,
        aggregate MAE, Mean Distance, PCK@0.2, and total evaluated
        keypoints. Returns None if no valid keypoints were evaluated.
    """

    # Get the directory containing the images for the current recording.
    frame_dir = DATA_ROOT / entry["frame_dir"]

    # Finds all JPG and PNG images in the recording directory.
    image_files = sorted(
        list(frame_dir.glob("*.jpg")) + # finds jpg files
        list(frame_dir.glob("*.png"))   # findspng files
    )

    # reference keypoint coordinates and confidence scores from the metadata
    reference_keypoints = entry["keypoint"][0, :, :17] / 4.0 # divided by four to scale them to the image coordinate system used by the evaluation
    reference_scores = entry["keypoint_score"][0, :, :17]

    # track metrics 
    total_mae = 0.0
    total_distance = 0.0
    total_pck = 0.0
    total_keypoints = 0
    matched_frames = 0
    missed_frames = 0

    # process every image in the recording
    for i, image_path in enumerate(image_files):
        
        # run YOLO on the current image
        results = model.predict(source=str(image_path), device=device, verbose=False)
        result = results[0] # prediction result for the current image

        # Verify YOLO produced any pose keypoints.
        # If not, the frame is counted as missed, and continue moves to the next frame.
        if result.keypoints is None or len(result.keypoints) == 0:
            missed_frames += 1
            continue

        # calls match_person() to find the YOLO detection that best matches the reference person in the current frame
        predicted_keypoints = match_person(reference_keypoints[i], reference_scores[i], result)

        # if no matching person is found count as missed and continue to next frame.
        if predicted_keypoints is None:
            missed_frames += 1
            continue

        # calculate the three evaluation metrics for the current frame.
        metrics = calculate_metrics(reference_keypoints[i], predicted_keypoints, reference_scores[i])

        # no valid keypoints to evaluate, count the frame as missed and continue to the next frame.
        if metrics is None:
            missed_frames += 1
            continue

        # accumulate metrics
        total_mae += metrics["MAE"] * metrics["Keypoints Evaluated"]
        total_distance += metrics["Mean Distance"] * metrics["Keypoints Evaluated"]
        total_pck += metrics["PCK@0.2"] * metrics["Keypoints Evaluated"]
        total_keypoints += metrics["Keypoints Evaluated"]

        # If we get here, the current frame was successfully evaluated with no errors
        matched_frames += 1

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_files)} frames")

    # prevents division by zero if no keypoints were evaluated
    if total_keypoints == 0:
        return None

    return {
        "recording": entry["frame_dir"],
        "frames": len(image_files),
        "matched_frames": matched_frames,
        "missed_frames": missed_frames,
        "MAE": total_mae / total_keypoints,
        "Mean Distance": total_distance / total_keypoints,
        "PCK@0.2": total_pck / total_keypoints,
        "Keypoints Evaluated": total_keypoints
    }


def main():
    """
    Run the pose estimation evaluation across all recordings.

    Loads reference keypoint metadata, initializes the YOLO pose model,
    evaluates each recording, and saves per-recording metrics to a CSV file.
    Prints aggregate metrics weighted by the number of evaluated keypoints.
    """

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # load reference keypoint metadata
    with open(DATA_ROOT / "keypoints.pkl", "rb") as f:
        data = pickle.load(f)

    print("Recordings found:", len(data))

    # load saved YOLO model
    model = YOLO("yolo26n-pose.pt")

    device = 0 if torch.cuda.is_available() else "cpu"

    results = [] # stores evaluation results

    # process every recording
    for i, entry in enumerate(data):

        print(
            f"\n[{i + 1}/{len(data)}] "
            f"Evaluating {entry['frame_dir']}"
        )

        # evaluate the current recording
        result = evaluate_recording(entry, model, device)

        # stores successful recording results and skips recordings without valid evaluations
        if result is not None:
            results.append(result)
        else:
            print("No valid frames evaluated.")

    if not results:
        raise RuntimeError("No recordings were evaluated.")

    # save results, these are per-recording
    output_file = Path("yolo_metrics.csv")

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "recording",
                "frames",
                "matched_frames",
                "missed_frames",
                "MAE",
                "Mean Distance",
                "PCK@0.2",
                "Keypoints Evaluated"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # aggregate results weighted by valid keypoints
    total_keypoints = sum(r["Keypoints Evaluated"] for r in results)

    print("\n========== FINAL RESULTS ==========")
    print("Recordings evaluated:", len(results))
    print("Total keypoints:", total_keypoints)

    # Calculating each chosen metric weighted average.
    for metric in ["MAE", "Mean Distance", "PCK@0.2"]:

        average = sum(r[metric] * r["Keypoints Evaluated"]nfor r in results) / total_keypoints
        print(f"{metric}: {average:.4f}")

    total_frames = sum(r["frames"] for r in results)
    matched_frames = sum(r["matched_frames"] for r in results)

    print("Total frames:", total_frames)
    print("Matched frames:", matched_frames)
    print("Missed frames:", total_frames - matched_frames)

    print("\nSaved results to:", output_file)


if __name__ == "__main__":
    main()
