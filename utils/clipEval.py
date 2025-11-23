# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from clip import compute_clip_score
from imggen import text2im
from imggen import load_pipeline
from imggen import generate_image_from_prompt
import numpy as np
import matplotlib.pyplot as plt
from urllib.request import urlretrieve
import pandas as pd
import os
import time

def get_dataset(local_path="resources/metadata.parquet"):
    """
    Loads the dataset from a local file if available; otherwise, downloads it.

    Args:
        local_path (str): File path to save or load the dataset.

    Returns:
        pd.DataFrame: DataFrame containing the 'prompt' column.
    """
    table_url = 'https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet'

    # Check if dataset exists locally
    if not os.path.exists(local_path):
        print("Downloading dataset...")
        urlretrieve(table_url, local_path)  # Download and save
    else:
        print("Loading dataset from local file...")

    # Load dataset from disk
    return pd.read_parquet(local_path, columns=['prompt'])


def sample_prompts(df, k, max_length=77):
    """
    Uniformly samples k prompts from the dataset.

    Args:
        df (pd.DataFrame): DataFrame containing the 'prompt' column.
        k (int): Number of prompts to sample.

    Returns:
        List of sampled prompts.
    """
    #Seed the generation
    np.random.seed(24)
    prompts = df.sample(n=k)['prompt'].tolist()
    #Check if prompts are longer than max word length and if so, resample until its not
    while any(len(prompt.split()) > max_length for prompt in prompts):
        print("A prompt violated max length constraint. Resampling...")
        prompts = df.sample(n=k)['prompt'].tolist()
    print("Prompts sampled successfully.")
    print("Prompts: ", prompts)
    return prompts






def generate_images(dicts, num_steps, pipe):
    images = []
    times = []
    for dict in dicts:
        height = dict['height']
        width = dict['width']
        prompt = dict['prompt']
        height = height - height % 16  
        width = width - width % 16

        #Start timer
        start = time.time()
        images.append(generate_image_from_prompt(pipe, prompt, width, height, num_inference_steps = num_steps, seed=24))
        #End timer
        end = time.time()
        times.append(end-start)
    

    return images, np.mean(times)

def get_prompts(dicts):
    prompts = []
    for dict in dicts:
        prompts.append(dict['prompt'])

    return prompts

def get_clip_scores(images, prompts):
    scores = []

    for i in range(len(images)):
        scores.append(compute_clip_score(images[i], prompts[i]))

    return np.mean(scores)


def evaluate(dicts, steps):
    scores = []
    mean_times = []
    pipe = load_pipeline()
    for i in range(len(steps)):
        images, mean_time = generate_images(dicts, int(steps[i]), pipe)
        mean_times.append(mean_time)
        prompts = get_prompts(dicts)
        score = get_clip_scores(images, prompts)
        print(f"Step: {steps[i]}, Score: {score}")
        scores.append(score)
    
    return steps, scores, mean_times


def plot(scores, steps):
    plt.plot(steps, scores)
    plt.xlabel('Number of Steps')
    plt.ylabel('CLIP Score')
    plt.title('CLIP Score vs Number of Steps')

    plt.show()

def evaluate_and_plot(n_prompts, steps, save = False, path = 'resources', data_dicts = None):
    
    if data_dicts is None:
        data = get_dataset()
        prompts = sample_prompts(data, n_prompts)
        data_dicts = []
        for prompt in prompts:
            data_dicts.append({'prompt': prompt, 'width': 224, 'height': 224})

    steps, scores, mean_times = evaluate(data_dicts, steps)
    if save:
        np.save(os.path.join(path, 'scores_mac_3.npy'), scores)
        np.save(os.path.join(path, 'steps_mac_3.npy'), steps)
        np.save(os.path.join(path, 'mean_times_mac_3.npy'), mean_times)
        
    plot(scores, steps)
    plt.plot(steps, mean_times)
    plt.xlabel('Number of Steps')
    plt.ylabel('Mean Time (s)')
    plt.title('Mean Time vs Number of Steps')
    plt.show()


data_dicts = [
    {"width": 224, "height": 224, "prompt": "A hyper-realistic portrait of an elderly woman with silver hair and piercing green eyes, deep wrinkles on her face, soft lighting creating a dramatic effect, 85mm lens, cinematic quality."},
    {"width": 224, "height": 224, "prompt": "A futuristic city street at night, filled with neon signs, holographic billboards, flying cars, and pedestrians in cyberpunk attire. Rain is reflecting the city lights on the pavement, creating a cinematic mood."},
    {"width": 224, "height": 224, "prompt": "A dreamlike landscape where the sky is made of swirling liquid gold, giant floating jellyfish illuminate the horizon, and a small wooden boat drifts through the air, surrounded by glowing fireflies."},
    {"width": 224, "height": 224, "prompt": "A close-up of a gourmet cheeseburger with a toasted brioche bun, juicy beef patty, melted cheddar cheese, fresh lettuce, tomato, and crispy bacon, with steam rising from it. Soft natural lighting."},
    {"width": 224, "height": 224, "prompt": "A majestic medieval castle perched on a misty mountain, with intricate stone carvings, towering spires, and a wooden drawbridge over a deep moat. The setting sun casts a warm golden glow on the scene."},
    {"width": 224, "height": 224, "prompt": "A professional sprinter mid-stride, dashing through the rain, water splashing around their feet, their muscles tensed, captured in slow-motion with dramatic lighting, highlighting every droplet."},
]


evaluate_and_plot(6, [5,10,15,20,25,30,35,40,45,50,55,60], save = True, path = 'resources/imgcomp_cuda', data_dicts=data_dicts)




