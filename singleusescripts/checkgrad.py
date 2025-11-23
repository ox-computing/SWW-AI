# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
# Import from results/imggen_CLIP&TimevSteps dir

root = "results/imggen_CLIP&TimevSteps"
times  = np.load(f"{root}/mean_times_mac_35.npy")
steps = np.load(f"{root}/steps_mac_35.npy")

# use polyfit to fit a 1st order polynomial
coeffs = np.polyfit(steps, times, 1)
# print slope of the line
slope = coeffs[0]
print(f"Slope: {slope:.2f} seconds per step")