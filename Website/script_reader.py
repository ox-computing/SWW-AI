# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from bs4 import BeautifulSoup
from diffusers import StableDiffusionPipeline
import torch
import os
import webbrowser
import gc
import time
from PIL import Image

starttime = time.time()

def load_pipeline():
    # pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5")
    pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base")

    # pipe = StableDiffusionPipeline.from_pretrained("CompVis/ldm-text2im-large-256", torch_dtype=torch.float16)
    pipe = pipe.to("mps") 
    pipe = pipe.to(torch.float16)
    return pipe

def reload_pipeline(pipe):
    del pipe
    torch.mps.empty_cache()
    gc.collect()
    pipe = load_pipeline()
    return pipe

def generate_image_from_prompt(pipe, prompt, output_path, width, height, num_inference_steps):
    print(f"Generating image for prompt: '{prompt}'")
    generator = torch.manual_seed(0)




    
    # Generate the image
    image = generate_image_rec(pipe, prompt, num_inference_steps, generator, width, height)
    
    
    # Save the image locally
    image.save(output_path)

    del image
    torch.mps.empty_cache()
    gc.collect()
    


def generate_image_rec(pipe, prompt, num_inference_steps, generator, width, height):
    result = pipe(prompt, num_inference_steps=num_inference_steps, generator=generator, width = width, height = height)
    image = result.images[0]
    nsfw = result.nsfw_content_detected
    if not nsfw:
        return image
    else:
        return generate_image_rec(pipe, prompt, int(num_inference_steps*1.2), generator, width, height)






def process_html(html_file, default = 512):
    # Read the HTML file
    with open(html_file, 'r') as file:
        html_content = file.read()

    # Parse the HTML with BeautifulSoup
    soup = BeautifulSoup(html_content, 'html.parser')
    pipe = load_pipeline()
    # Find all image prompts and replace them with generated images
    image_sections = soup.find_all('div', class_='image-section')
    for i, section in enumerate(image_sections):
        # Find the <img> tag and extract the prompt from the 'src' attribute
        img_tag = section.find('img')
        img_src = img_tag['src']
        prompt = img_tag.get('data-prompt', '').replace('_', ' ')
        size = img_tag.get('data-size', '')
        quality = img_tag.get('data-quality', 'L') 

        # Extract the prompt after "/generate_image/"
        if '/generate_image' in img_src:
            # Parse size if it's provided
            if size and 'x' in size:
                width, height = map(int, size.split('x'))
                if width % 8  != 0 or height % 8 != 0:
                    width = width - width % 8
                    height = height - height % 8
                    print(f"Invalid size, must be divisible by 8. Changing to {width}x{height}")

            else:
                width, height = 512, 512

            # Set inference steps based on quality flag
            quality_map = {'H': 60, 'M': 40, 'L': 20}
            num_inference_steps = quality_map.get(quality, 20)  # Default to low quality

            print(f"Extracted prompt: '{prompt}', size: {width}x{height}, quality: {quality}")

            # Define where to save the generated image
            image_filename = f"generated_image_{i}.png"
            image_path = os.path.join('generated_images', image_filename)
            
            # Generate the image based on the prompt
            os.makedirs('generated_images', exist_ok=True)
            generate_image_from_prompt(pipe, prompt, image_path, width, height, num_inference_steps)
            # Update the <img> tag to point to the generated image
            img_tag['src'] = os.path.join('../',image_path)  # Point to the local image

    # Output file name
    output_file = 'templates/site_gen.html'

    # Write the modified HTML back to a file
    with open(output_file, 'w') as file:
        file.write(str(soup))

    print(f"Finished processing HTML and generating images. Opening '{output_file}' in the browser...")

    # Automatically open the generated HTML in the default web browser
    webbrowser.open(f'file://{os.path.abspath(output_file)}')
    torch.mps.empty_cache()
    gc.collect()


# Example Usage
html_file = 'templates/site_prompts.html'  # The HTML file with prompts


process_html(html_file)

endtime = time.time()
print(f"Time taken: {endtime - starttime} seconds")