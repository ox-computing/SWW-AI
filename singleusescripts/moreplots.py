# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import numpy as np
import matplotlib.pyplot as plt

# Load data
root = "results/imggen_timevsize"
n_steps = 15

sizes_cuda = np.load(f"{root}/sizes_cuda.npy")
sizes_mac = np.load(f"{root}/sizes_mac.npy")
times_cuda = np.load(f"{root}/times_cuda.npy")
times_mac = np.load(f"{root}/times_mac.npy")

times_cuda_norm = times_cuda / n_steps
times_mac_norm = times_mac / n_steps

print(times_cuda[-5])
print(times_mac[-5])
# Set figure size for side-by-side plots
fig, axs = plt.subplots(1, 2, figsize=(12, 5), dpi=100)

# Plot 1: Total Time vs Image Size
axs[0].plot(sizes_mac, times_mac, label="M1 Pro with MPS", color="tab:blue", marker="o")
axs[0].plot(sizes_cuda, times_cuda, label="NVIDIA RTX 4000 Ada", color="tab:orange", marker="s", linestyle="--")
axs[0].set_title("Total Time vs Image Size", fontsize=14)
axs[0].set_xlabel("Image Size", fontsize=12)
axs[0].set_ylabel("Time Taken (s)", fontsize=12)
axs[0].legend()

# Plot 2: Time per Iteration vs Image Size
axs[1].plot(sizes_mac, times_mac_norm, label="M1 Pro with MPS", color="tab:blue", marker="o")
axs[1].plot(sizes_cuda, times_cuda_norm, label="NVIDIA RTX 4000 Ada", color="tab:orange", marker="s", linestyle="--")
axs[1].set_title("Time per Iteration vs Image Size", fontsize=14)
axs[1].set_xlabel("Image Size", fontsize=12)
axs[1].set_ylabel("Time per Iteration (s)", fontsize=12)
axs[1].legend()
# grid
axs[0].grid()
axs[1].grid()



plt.tight_layout()
plt.show()
