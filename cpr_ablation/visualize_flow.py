#!/usr/bin/env python3

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import hsv_to_rgb

# path to directory the flow features will be stored in
FLOW_DIR = Path("flow_features")

# dictionary of strong and weak performing recordings these will be used in my report
recordings = {
    "Weak | SupC14/SupC12/r01": "SupC14_Dataset__SupC12__r01",
    "Weak | SupC14/SupC10/r00": "SupC14_Dataset__SupC10__r00",
    "Strong | C09_S1/r01": "CPR_Dataset_S1__C09_S1__r01",
    "Strong | C09_S0/r08": "CPR_Dataset_S0__C09_S0__r08",
}

channels = ["ch0", "ch1", "ch2"] # the three camera views associated w/ each recording
frame_indices = [0, 3, 7, 11, 14] # selecting every 4th frame to visualize, model uses stride 4

# Load all flow files and calculate a shared brightness scale.
flow_data = {} # optical flow arrays for each recording and channel
all_magnitudes = [] # all motion magnitude values, will be used for brightness scale

# Loop through each provided recording
for recording_label, prefix in recordings.items():
    for channel in channels:
        # Find the corresponding flow file for each recording and channel, make sure the file exists
        path = FLOW_DIR / f"{prefix}__{channel}.npz" 

        if not path.exists():
            print("MISSING:", path)
            continue

        # load the saved optical flow
        flow = np.load(path)["flow"]
        flow_data[(recording_label, channel)] = flow

        # magnitude of optical flow at every pixel
        magnitude = np.sqrt(flow[0]**2 + flow[1]**2)
        all_magnitudes.extend(magnitude.flatten())

# use one shared scale so brightness is comparable across recordings
vmax = np.percentile(all_magnitudes, 99)

print("Shared 99th percentile magnitude:", vmax)

# figure with 12 rows and 5 columns
# (recordings * channels, frame pairs)
fig, axes = plt.subplots(
    12, 5,
    figsize=(17, 25),
    squeeze=False
)

row = 0

# loop through recordings and channels
for recording_label in recordings:
    for channel in channels:
        ax_row = axes[row]
        key = (recording_label, channel) # recording and channel combination in the flow_data dictionary

        if key not in flow_data:
            ax_row[0].text(0.5, 0.5, "Missing file", ha="center", va="center")
            row += 1
            continue

        flow = flow_data[key]

        # loop through the five selected frame pairs
        for col, frame_idx in enumerate(frame_indices):
            u = flow[0, frame_idx] # horizontal motion
            v = flow[1, frame_idx]  # vertical motion

            magnitude = np.sqrt(u**2 + v**2) # how much each pixel moves
            angle = np.arctan2(v, u) # direction of pixel movement

            # converts flow into an HSV image
            hsv = np.zeros((128, 171, 3), dtype=np.float32)
            hsv[..., 0] = (angle + np.pi) / (2 * np.pi)
            hsv[..., 1] = 1.0
            hsv[..., 2] = np.clip(magnitude / (vmax + 1e-8), 0, 1)

            ax_row[col].imshow(hsv_to_rgb(hsv))
            ax_row[col].axis("off")

            if row == 0:
                ax_row[col].set_title(f"Pair {frame_idx} → {frame_idx + 1}")

        ax_row[0].text(
            -0.12, 0.5,
            f"{recording_label}\n{channel}",
            transform=ax_row[0].transAxes,
            ha="right",
            va="center",
            fontsize=9
        )

        row += 1

fig.suptitle(
    "RAFT Optical Flow: Two Weak vs. Two Strong Recordings",
    fontsize=16
)

fig.subplots_adjust(
    left=0.29,
    right=0.99,
    top=0.96,
    bottom=0.02,
    wspace=0.08,
    hspace=0.25
)

plt.savefig(
    "raft_flow_comparison_bright.png",
    dpi=200,
    bbox_inches="tight"
)

print("Saved raft_flow_comparison_bright.png")
