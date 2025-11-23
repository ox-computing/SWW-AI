# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from transformers import pipeline
import os
from PIL import Image
import gc
import requests
import re

def roundsize(width, height):
    """
    Rounds the width and height to the nearest multiple of 8.

    """
    return width - width % 16, height - height % 16

def im2text(image_dir):
    """
    Generates prompts from a directory of images.

    Args:
        image_dir: String for the path to the directory containing images.

    Returns:
        List of dictionaries containing image name, width, height, and prompt.
    """
    pipe = pipeline("image-to-text", model="Salesforce/blip-image-captioning-large")
    paths = []  #List of image paths

    data = [] #List of dictionaries containing image name, width, height, and prompt
    
    for filename in os.listdir(image_dir):
        #Get the full path of the image for captioning
        image_path = os.path.join(image_dir, filename)
        paths.append(image_path)

        #Extract the actual name
        name_without_suffix, _ = os.path.splitext(filename)

        #Extract dimensions and floor to nearest multiple of 8
        with Image.open(image_path) as img:
            width, height = img.size
            width, height = roundsize(width, height)

        #Add image data to the data dictionary
        data.append({'name': name_without_suffix, 'width': width, 'height': height})
    
    #Process images in parallel
    result = pipe(paths)
    prompts = extract_prompts(result)

    #Add prompts to the data dictionary
    for i in range(len(data)):
        data[i]['prompt'] = prompts[i]

    del pipe
    gc.collect()
    print("All images captioned successfully.")
    return data


def extract_prompts(prompts):
    """
    Extracts string prompts from pipe return object.

    Args:
        prompts: List of dictionaries returned from pipe.

    Returns:
        List of strings containing the generated text prompts
    """
    result = []
    for prompt in prompts:
        result.append(convert_desc_to_prompt(prompt[0]['generated_text']))
    return result

def convert_desc_to_prompt(desc):
    """
    Converts a description to a prompt.

    Args:
        desc: String containing the description.

    Returns:
        String containing the prompt.
    """

    url = "http://localhost:11434/api/generate"
    model = "deepseek-r1:8b" 
    prompt = "Convert this to a noun phrase style description: " + desc

    headers = {
    "Content-Type": "application/json",
    } 


    data = {
    "model": model,
    "prompt": prompt,
    "stream": False
    }
    print("Sent Prompt: " + prompt)
    response = requests.post(url, json = data, headers = headers).json()["response"]
    if response[:7] != "<think>":
        print("Error:  no think")
    else:
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).lstrip()
        return response


if __name__ == '__main__':
    image_dir = 'imgs'
    result = im2text(image_dir)
    print(result)
