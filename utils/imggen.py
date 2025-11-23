# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from diffusers import StableDiffusion3Pipeline
from diffusers import StableDiffusionPipeline
from diffusers import DiffusionPipeline
import os
import torch
import gc
from matplotlib import pyplot as plt
from PIL import Image   


def text2im(data_dict, num_inference_steps=30, seed=24):
    """
    Generate images from a data dictionary

    Args:
        data_dict: Dictionary containing fields  width, height, and prompt.

    Returns:
        None
    """
    pipe = load_pipeline()

    
    prompt = data_dict['prompt']
    width = data_dict['width']
    height = data_dict['height']
    width = width - width % 16
    height = height - height % 16


    return generate_image_from_prompt(pipe, prompt, width, height, num_inference_steps, seed)


def load_pipeline(use_schnell=False):
    """
    Loads the Stable Diffusion pipeline for generating images from text prompts.

    """
    print("Loading Stable Diffusion pipeline...")
    if use_schnell:
        pipe = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    else:
        pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3-medium-diffusers", text_encoder_3=None,
        tokenizer_3=None, torch_dtype = torch.float16)
        # pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base", torch_dtype = torch.float16)
    pipe.enable_attention_slicing()
    if torch.cuda.is_available():
        pipe.to("cuda")
        print("CUDA Enabled")
    elif torch.backends.mps.is_available():
        pipe.to("mps")
        print("mps Enabled")
    else:
        pipe.to("cpu")
        print("CPU Enabled")
    print("Pipeline loaded.")
    return pipe

def generate_image_from_prompt(pipe, prompt, width, height, num_inference_steps = 20, seed = 24, guidance_scale=4.5):
    """
    Generates and saves an image from its prompt and metadata.

    Args:
        pipe: Stable Diffusion pipeline for generating images.
        prompt: String for the text prompt.
        width: Integer for the width of the image must divide 8.
        height: Integer for the height of the image must divide 8.
        num_inference_steps: Integer for the number of inference steps.
        seed: Integer for the random seed.
    Returns:
        None
    """
    print(f"Generating image for prompt: '{prompt}'")
    generator = torch.manual_seed(seed)
    image = pipe(prompt, num_inference_steps=num_inference_steps, generator=generator, width=width, height=height, guidance_scale=guidance_scale).images[0]
    return image



