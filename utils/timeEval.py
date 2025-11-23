# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


from imggen import generate_image_from_prompt
import numpy as np
import time
from imggen import load_pipeline
from matplotlib import pyplot as plt




def generate_images(sizes, prompt, n_steps = 20):
    pipe = load_pipeline()
    times = []
    for i, size in enumerate(sizes):
        # Display progress
        print(f"Generating images for size {i+1} out of {len(sizes)}")
        start = time.time()
        img = generate_image_from_prompt(pipe, prompt, size, size, num_inference_steps = n_steps, seed=24)
        end = time.time()
        times.append(end-start)
    return times


n_steps = 15
# prompt=  "A hyper-realistic portrait of an elderly woman with silver hair and piercing green eyes, deep wrinkles on her face, soft lighting creating a dramatic effect, 85mm lens, cinematic quality."
# sizes = [128, 256, 384, 512, 640, 768, 896, 1024]

# times = generate_images(sizes, prompt, n_steps)
# np.save('resources/timecomp/times_mac.npy', times)
# np.save('resources/timecomp/sizes_mac.npy', sizes)

sizes_mac = np.load('resources/timecomp/sizes_mac.npy')
times_mac = np.load('resources/timecomp/times_mac.npy')
sizes_cuda = np.load('resources/timecomp/sizes_cuda.npy')
times_cuda = np.load('resources/timecomp/times_cuda.npy')

print(times_cuda[0])
print(times_cuda[-1])


#Plot the time taken versus image size, and the time taken per iteration versus image size on subplots

# Create figure and subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# --- Subplot 1: Total Time ---
axes[0].plot(sizes_mac, times_mac, marker='o', linestyle='-', label='Mac')
axes[0].plot(sizes_cuda, times_cuda, marker='s', linestyle='--', label='CUDA')
axes[0].set_xlabel('Image Size')
axes[0].set_ylabel('Time Taken (s)')
axes[0].set_title('Total Time vs Image Size')
axes[0].legend()
axes[0].grid(True)

# --- Subplot 2: Time per Iteration ---
axes[1].plot(sizes_mac, np.array(times_mac)/n_steps, marker='o', linestyle='-', label='Mac')
axes[1].plot(sizes_cuda, np.array(times_cuda)/n_steps, marker='s', linestyle='--', label='CUDA')
axes[1].set_xlabel('Image Size')
axes[1].set_ylabel('Time per Iteration (s)')
axes[1].set_title('Time per Iteration vs Image Size')
axes[1].legend()
axes[1].grid(True)

# Adjust layout and display
plt.tight_layout()
plt.show()










            

