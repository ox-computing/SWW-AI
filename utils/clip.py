# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image


def compute_clip_score(image, text_prompt):
    """
    Computes CLIP score between a given image and text prompt.

    Args:
        image: image file.
        text_prompt (str): The text prompt to compare with the image.

    Returns:
        float: CLIP similarity score (cosine similarity).
    """
    # Load and preprocess the image
    # Load CLIP model and processor
    model_name = "openai/clip-vit-large-patch14"  # You can use other variants like "ViT-L/14"
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)


    # Tokenize text and preprocess image
    inputs = processor(text=[text_prompt], images=image, return_tensors="pt", padding=True)

    # Compute embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        image_embeds = outputs.image_embeds  # Image feature vector
        text_embeds = outputs.text_embeds    # Text feature vector

    # Normalize the embeddings
    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    # Compute cosine similarity (CLIP Score)
    clip_score = (image_embeds @ text_embeds.T).item()

    return clip_score


model_name = "openai/clip-vit-large-patch14"  # You can use other variants like "ViT-L/14"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)