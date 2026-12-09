#!/usr/bin/env python3

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# path to directory the pose features will be stored in
POSE_DIR = Path("pose_features")

# dictionary of strong and weak performing recordings these will be used in my report
recordings = {
    "Weak 1: C12_S0/r06/ch1": "CPR_Dataset_S0__C12_S0__r06__ch1",
    "Weak 2: C09_S0/r01/ch1": "CPR_Dataset_S0__C09_S0__r01__ch1",
    "Strong 1: C08_S1/r01/ch0": "CPR_Dataset_S1__C08_S1__r01__ch0",
    "Strong 2: C03_S1/r10/ch0": "CPR_Dataset_S1__C03_S1__r10__ch0",
}

# COCO 17-keypoint skeleton connections
skeleton = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8),
    (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]

# visualize every 4th frame
frame_indices = [0, 3, 7, 11, 15]

# create the figure for each recording in recording dict
fig, axes = plt.subplots(4, 5, figsize=(17, 13))

for row, (label, filename) in enumerate(recordings.items()): 
    path = POSE_DIR / f"{filename}.npz"
    data = np.load(path)
    keypoints = data["keypoints"].reshape(16, 17, 3) # (# of sampled frames, # of keypoints per frame, Information stored for each keypoint)

    for col, frame_idx in enumerate(frame_indices):
        ax = axes[row, col]
        frame = keypoints[frame_idx] # 17 keypoints for that frame

        x = frame[:, 0] # x coordinates for all 17 keypoints
        y = frame[:, 1] # y coordinates for all 17 keypoints
        confidence = frame[:, 2] # confidence scores

        # draw only keypoints with nonzero coordinates and confidence
        valid = (confidence > 0) & (x > 0) & (y > 0)

        # draws skeleton connections
        for a, b in skeleton:
            if valid[a] and valid[b]:
                ax.plot(
                    [x[a], x[b]],
                    [y[a], y[b]],
                    linewidth=2
                )

        ax.scatter(
            x[valid],
            y[valid],
            s=18
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.set_title(f"Frame {frame_idx}")
        ax.axis("off")

    axes[row, 0].set_ylabel(
        label,
        rotation=0,
        labelpad=105,
        va="center"
    )

plt.suptitle(
    "YOLO Pose Estimation: Weak vs. Strong Recordings",
    fontsize=16
)
plt.tight_layout()
plt.savefig("yolo_pose_comparison.png", dpi=200, bbox_inches="tight")
print("Saved yolo_pose_comparison.png")
