# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


#import image library
from PIL import Image
from clip import compute_clip_score
import numpy as np
from matplotlib import pyplot as plt

def generate_random_image():
    random_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)

    # Convert to a PIL Image
    return Image.fromarray(random_array)



#load the image from file

# images = []
# random_images = []
# prompts = []
# images.append(Image.open('resources/imgcomp_cuda/DALLE1.jpg'))
# images.append(Image.open('resources/imgcomp_cuda/DALLE2.jpg'))
# images.append(Image.open('resources/imgcomp_cuda/DALLE3.jpg'))
# images.append(Image.open('resources/imgcomp_cuda/DALLE4.jpg'))
# images.append(Image.open('resources/imgcomp_cuda/DALLE5.jpg'))
# images.append(Image.open('resources/imgcomp_cuda/DALLE6.jpg'))


# prompts.append("A hyper-realistic portrait of an elderly woman with silver hair and piercing green eyes, deep wrinkles on her face, soft lighting creating a dramatic effect, 85mm lens, cinematic quality.")
# prompts.append("A futuristic city street at night, filled with neon signs, holographic billboards, flying cars, and pedestrians in cyberpunk attire. Rain is reflecting the city lights on the pavement, creating a cinematic mood.")
# prompts.append("A dreamlike landscape where the sky is made of swirling liquid gold, giant floating jellyfish illuminate the horizon, and a small wooden boat drifts through the air, surrounded by glowing fireflies.")
# prompts.append("A close-up of a gourmet cheeseburger with a toasted brioche bun, juicy beef patty, melted cheddar cheese, fresh lettuce, tomato, and crispy bacon, with steam rising from it. Soft natural lighting.")
# prompts.append("A majestic medieval castle perched on a misty mountain, with intricate stone carvings, towering spires, and a wooden drawbridge over a deep moat. The setting sun casts a warm golden glow on the scene.")
# prompts.append("A professional sprinter mid-stride, dashing through the rain, water splashing around their feet, their muscles tensed, captured in slow-motion with dramatic lighting, highlighting every droplet.")

# for i in range(len(images)):
#     random_images.append(generate_random_image())


# clip_total = 0
# clip_total_random = 0

# for i in range(len(images)):
#     clip_total += compute_clip_score(images[i], prompts[i])
#     clip_total_random += compute_clip_score(random_images[i], prompts[i])

# clip_avg_DALLE = clip_total / len(images)
# clip_avg_random = clip_total_random / len(images)

scores_mac_35 = np.load('resources/imgcomp_cuda/scores_mac_35.npy')
steps_mac_35 = np.load('resources/imgcomp_cuda/steps_mac_35.npy')
mean_times_mac_35 = np.load('resources/imgcomp_cuda/mean_times_mac_35.npy')

scores_mac_21 = np.load('resources/imgcomp_cuda/scores_mac_21.npy')
steps_mac_21 = np.load('resources/imgcomp_cuda/steps_mac_21.npy')
mean_times_mac_21 = np.load('resources/imgcomp_cuda/mean_times_mac_21.npy')

score_mac_3 = np.load('resources/imgcomp_cuda/scores_mac_3.npy')
steps_mac_3 = np.load('resources/imgcomp_cuda/steps_mac_3.npy')
mean_times_mac_3 = np.load('resources/imgcomp_cuda/mean_times_mac_3.npy')

scores_cuda_35 = np.load('resources/imgcomp_cuda/scores_cuda_35.npy')
steps_cuda_35 = np.load('resources/imgcomp_cuda/steps_cuda_35.npy')
mean_times_cuda_35 = np.load('resources/imgcomp_cuda/mean_times_cuda_35.npy')

scores_cuda_21 = np.load('resources/imgcomp_cuda/scores_cuda_21.npy')
steps_cuda_21 = np.load('resources/imgcomp_cuda/steps_cuda_21.npy')
mean_times_cuda_21 = np.load('resources/imgcomp_cuda/mean_times_cuda_21.npy')

scores_cuda_3 = np.load('resources/imgcomp_cuda/scores_cuda_3.npy')
steps_cuda_3 = np.load('resources/imgcomp_cuda/steps_cuda_3.npy')
mean_times_cuda_3 = np.load('resources/imgcomp_cuda/mean_times_cuda_3.npy')


scores_DALLE = np.load('resources/scores_DALLE.npy')
scores_random = np.load('resources/scores_random.npy')

# scores_DALLE = np.ones_like(scores_mac) * clip_avg_DALLE
# scores_random = np.ones_like(scores_mac) * clip_avg_random

# np.save('resources/scores_DALLE.npy', scores_DALLE)
# np.save('resources/scores_random.npy', scores_random)


# plt.scatter(mean_times_mac, scores_mac, label='SD 3.5 Med - M1 Pro with MPS')
# plt.scatter(mean_times_cuda, scores_cuda, label='SD 3.5 Med - NVIDIA RTX 4000 Ada')
# plt.plot(mean_times_mac, scores_DALLE, label='DALLE-3 - OpenAI Server')
# plt.plot(mean_times_mac, scores_random, label='Random Image')
# plt.xlabel('Mean Time to Generate Image (s)')
# plt.ylabel('CLIP Score')
# plt.title('CLIP Score vs Mean Time to Generate Image')
# plt.legend()
# plt.show()

# Compute Least Squares Estimation (LSE) for a linear fit: y = mx + c
m_mac_35, c_mac_35 = np.polyfit(steps_mac_35, mean_times_mac_35, 1)
m_mac_21, c_mac_21 = np.polyfit(steps_mac_21, mean_times_mac_21, 1)
m_mac_3, c_mac_3 = np.polyfit(steps_mac_3, mean_times_mac_3, 1)
m_cuda_35, c_cuda_35 = np.polyfit(steps_cuda_35, mean_times_cuda_35, 1)
m_cuda_21, c_cuda_21 = np.polyfit(steps_cuda_21, mean_times_cuda_21, 1)
m_cuda_3, c_cuda_3 = np.polyfit(steps_cuda_3, mean_times_cuda_3, 1)

# Print the coefficients
print(f"Mac 3.5: y = {m_mac_35:.4f}x + {c_mac_35:.4f}")
print(f"Mac 2.1: y = {m_mac_21:.4f}x + {c_mac_21:.4f}")
print(f"Mac 3: y = {m_mac_3:.4f}x + {c_mac_3:.4f}")
print(f"CUDA 3.5: y = {m_cuda_35:.4f}x + {c_cuda_35:.4f}")
print(f"CUDA 2.1: y = {m_cuda_21:.4f}x + {c_cuda_21:.4f}")
print(f"CUDA 3: y = {m_cuda_3:.4f}x + {c_cuda_3:.4f}")

# Create subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# **Subplot 1: CLIP Score vs Inference Steps**
axes[0].plot(steps_mac_35, scores_mac_35, marker='o', linestyle='-', label='SD 3.5 Med - M1 Pro with MPS', color = 'red')
axes[0].plot(steps_mac_21, scores_mac_21, marker='o', linestyle='-', label='SD 2.1 Base - M1 Pro with MPS', color = 'blue')
axes[0].plot(steps_mac_3, score_mac_3, marker='o', linestyle='-', label='SD 3 Med - M1 Pro with MPS', color = 'black')
axes[0].plot(steps_cuda_35, scores_cuda_35, marker='o', linestyle='--', label='SD 3.5 Med - NVIDIA RTX 4000 Ada', color = 'green')
axes[0].plot(steps_cuda_21, scores_cuda_21, marker='o', linestyle='--', label='SD 2.1 Base - NVIDIA RTX 4000 Ada', color = 'orange')
axes[0].plot(steps_cuda_3, scores_cuda_3, marker='o', linestyle='--', label='SD 3 Med - NVIDIA RTX 4000 Ada', color = 'purple')
axes[0].plot(steps_mac_35, scores_DALLE, linestyle='-', label='DALLE-3 - OpenAI Server')
axes[0].plot(steps_mac_35, scores_random, linestyle='-', label='Random Image')
axes[0].set_xlabel('Number of Inference Steps')
axes[0].set_ylabel('CLIP Score')
axes[0].set_title('CLIP Score vs Inference Steps')
axes[0].legend().set_draggable(True)
axes[0].grid(True)

# **Subplot 2: Mean Time vs Inference Steps**
axes[1].plot(steps_mac_35, mean_times_mac_35, marker='o', linestyle='-', label='SD 3.5 Med - M1 Pro with MPS', color = 'red')
axes[1].plot(steps_mac_21, mean_times_mac_21, marker='o', linestyle='-', label='SD 2.1 Base - M1 Pro with MPS', color = 'blue')
axes[1].plot(steps_mac_3, mean_times_mac_3, marker='o', linestyle='-', label='SD 3 Med - M1 Pro with MPS', color = 'black')
axes[1].plot(steps_cuda_35, mean_times_cuda_35, marker='o', linestyle='--', label='SD 3.5 Med - NVIDIA RTX 4000 Ada', color = 'green')
axes[1].plot(steps_cuda_21, mean_times_cuda_21, marker='o', linestyle='--', label='SD 2.1 Base - NVIDIA RTX 4000 Ada', color = 'orange')
axes[1].plot(steps_cuda_3, mean_times_cuda_3, marker='o', linestyle='--', label='SD 3 Med - NVIDIA RTX 4000 Ada', color = 'purple')
axes[1].set_xlabel('Number of Inference Steps')
axes[1].set_ylabel('Mean Time to Generate Image (s)')
axes[1].set_title('Mean Time vs Inference Steps')
axes[1].legend()
axes[1].grid(True)



plt.tight_layout()

# Show the figure
plt.show()











