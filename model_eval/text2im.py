# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from diffusers import StableDiffusionPipeline
from diffusers import StableDiffusion3Pipeline
import os
import torch
import gc

#Takes a list 
def text2im(data_list, save_dir):
    """
    Generate images from a list of data dictionaries

    Args:
        data_list: List of dictionaries containing fields name, width, height, and prompt.
        save_dir: String for the path to save images to.

    Returns:
        None
    """
    pipe = load_pipeline(useSD3=True)

    for i in range(len(data_list)):
        name = data_list[i]['Name']
        prompt = data_list[i]['Prompt']
        width = data_list[i]['Width']
        height = data_list[i]['Height']
        if width % 16 != 0:
            width = width - (width % 16)
            print(f"Width of image {name} is not divisible by 16. Adjusted to {width}.")
        if height % 16 != 0:
            height = height - (height % 16)
            print(f"Height of image {name} is not divisible by 16. Adjusted to {height}.")
        output_path = os.path.join(save_dir, f"{name}.jpg")

        num_inference_steps = 30
        seed = 24
        generate_image_from_prompt(pipe, prompt, output_path, width, height, num_inference_steps, seed)
    
    print("All images generated successfully.")

def load_pipeline(useSD3 = False):
    """
    Loads the Stable Diffusion pipeline for generating images from text prompts.

    """
    print("Loading Stable Diffusion pipeline...")
    if useSD3:
        pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium", text_encoder_3=None,
        tokenizer_3=None, torch_dtype = torch.float16)
        pipe.enable_attention_slicing()
    else:
        pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base", torch_dtype = torch.float16)    
    pipe = pipe.to("mps") 
    print("Pipeline loaded.")
    return pipe

def generate_image_from_prompt(pipe, prompt, output_path, width, height, num_inference_steps, seed):
    """
    Generates and saves an image from its prompt and metadata.

    Args:
        pipe: Stable Diffusion pipeline for generating images.
        prompt: String for the text prompt.
        output_path: String for the path to save the generated image.
        width: Integer for the width of the image must divide 8.
        height: Integer for the height of the image must divide 8.
        num_inference_steps: Integer for the number of inference steps.
        seed: Integer for the random seed.
    Returns:
        None
    """
    print(f"Generating image for prompt: '{prompt}'")
    generator = torch.manual_seed(seed)
    image = pipe(prompt, num_inference_steps=num_inference_steps, generator=generator, width=width, height=height).images[0]
    image.save(output_path)
    del image
    torch.mps.empty_cache()
    gc.collect()

