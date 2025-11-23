# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from diffusers import StableDiffusionPipeline
import os
import torch
import gc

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


def load_pipeline():
    """
    Loads the Stable Diffusion pipeline for generating images from text prompts.

    """
    print("Loading Stable Diffusion pipeline...")
    pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-3.5-large-turbo")
    pipe = pipe.to("mps") 
    pipe = pipe.to(torch.float16)
    print("Pipeline loaded.")
    return pipe

if __name__ == '__main__':
    data_list = [
        {
            'name': '1st-yr-mech2-2016-_dsc1799',
            'prompt': 'Four students in a laboratory',
            'width': 1024,
            'height': 1024
        }
    ]
    save_dir = 'generated_images'
    pipe = load_pipeline()
    for i in range(len(data_list)):
        name = data_list[i]['name']
        prompt = data_list[i]['prompt']
        width = data_list[i]['width']
        height = data_list[i]['height']

        output_path = os.path.join(save_dir, f"{name}.png")

        num_inference_steps = 50
        seed = 42
        generate_image_from_prompt(pipe, prompt, output_path, width, height, num_inference_steps, seed)
    
    print("All images generated successfully.")