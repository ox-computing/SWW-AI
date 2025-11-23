# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import matplotlib.pyplot as plt

# Data
models = ["DALLE 3", "SD 2.1 Base", "SD 3 Med", "Recraft V3"]
scores = [965.5, 750, 941.8, 1147.0]
n_samples = [161483, 207498, 147694, 109602]

# Set figure size
plt.figure(figsize=(8, 5))

# Define colors for bars
colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]  # Muted academic-style colors
bars = plt.bar(models, scores, color=colors, edgecolor="black", alpha=0.85, label="Score")

# Annotate bars with **Score (inside the bars)**
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 50,  # Adjust placement
             f"ELO Score: {score:.1f}", ha='center', va='top', fontsize=11, color="white", fontweight="bold")

# Annotate bars with **Number of Samples (above the bars)**
for bar, samples in zip(bars, n_samples):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,  # Adjust above bar
             f"Comparisons: {samples:,}", ha='center', fontsize=11, color="black", fontweight="bold")

# Labels and formatting
plt.xlabel("Model", fontsize=14, fontweight="bold")
plt.ylabel("ELO Score", fontsize=14, fontweight="bold")
plt.title("ELO Scores for a Variety of Models", fontsize=16, fontweight="bold", pad=15)

# Add grid for better readability
plt.grid(axis="y", linestyle="--", alpha=0.6)

# Remove unnecessary top and right spines for a cleaner look
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)



# Display the plot
plt.tight_layout()
plt.show()