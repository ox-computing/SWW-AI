# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from bs4 import BeautifulSoup
from mediagen import generate_media
import json
import os
from imggen import load_pipeline

def parse_and_generate(html_path, image_save_dir):
    """
    Parses an HTML file, finds generated-content tags, constructs requests 
    for generate_media(), and replaces placeholders with generated media.
    
    :param html_path: The path to the HTML file to be processed
    :return: None (modifies the HTML file in place)
    """

    # Read the HTML file
    with open(html_path, "r", encoding="utf-8") as file:
        soup = BeautifulSoup(file, 'html.parser')

    # Find all generated-content elements
    generated_elements = soup.find_all(class_="generated-content")
    pipe = load_pipeline()
    for element in generated_elements:
        content_type = element.get("content-type")

        if content_type == "image":
            img_data = element.get("metadata")

            if img_data:
                try:
                    img_dict = json.loads(img_data)
                    prompt = img_dict.get("Prompt", "Generated Image")
                    width = int(img_dict.get("Width"))
                    height = int(img_dict.get("Height"))
                    name = img_dict.get("Name")
                except json.JSONDecodeError:
                    print(f"Skipping invalid JSON in metadata: {img_data}")
                    continue

            # Construct the request dictionary
            request_data = {
                "media_type": "img",
                "data": {
                    "prompt": prompt,
                    "width": width,
                    "height": height
                }
            }

            # Generate image
            generated_img = generate_media(request_data, pipe)

            filename = f"{name}.jpg"
            file_path = os.path.join(image_save_dir, filename)
            relative_path = os.path.relpath(file_path, start=os.path.dirname(html_path))
            generated_img.save(file_path)
            # Replace placeholder with the generated image
            img_tag = soup.new_tag("img", src=relative_path, alt=f"Generated: {prompt}")
            element.clear()
            element.append(img_tag)


        elif content_type == "text":
            # Extract text parameters
            text_data = element.get("metadata")

            if text_data:
                try:
                    text_dict = json.loads(text_data)
                    title = text_dict.get("title", "Generated Text")
                    bullets = text_dict.get("content", [])
                    n_words = int(text_dict.get("n_words"))  # Estimate total word count
                except json.JSONDecodeError:
                    print(f"Skipping invalid JSON in data-text: {text_data}")
                    continue

                # Construct the request dictionary
                request_data = {
                    "media_type": "text",
                    "data": {
                        "n_words": n_words,
                        "bullets": bullets
                    }
                }

                # Generate text using the assumed function
                generated_text = generate_media(request_data, pipe)

                # Replace placeholder with the generated text
                title_tag = soup.new_tag("h2")
                title_tag.string = title

                paragraph_tag = soup.new_tag("p")
                paragraph_tag.string = generated_text

                element.clear()
                element.append(title_tag)
                element.append(paragraph_tag)

    # Write the updated HTML back to a file
    base_dir, filename = os.path.split(html_path)
    name, ext = os.path.splitext(filename)
    new_html_path = os.path.join(base_dir, f"{name}_processed{ext}")

    with open(new_html_path, "w", encoding="utf-8") as file:
        file.write(str(soup))

    print(f"Processed HTML saved to: {new_html_path}")
    return new_html_path