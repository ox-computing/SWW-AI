# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import torch
from diffusers import StableDiffusion3Pipeline

pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium", text_encoder_3=None,
    tokenizer_3=None, torch_dtype = torch.float16)

pipe.enable_attention_slicing()
pipe.to("mps")

response = pipe(
    "Generate a picture of Tom Cruise skateboarding",
    num_inference_steps=60,
    guidance_scale=4.5,width = 512, height = 512
)
torch.mps.synchronize()

image = response.images[0]
print("Image Generated")
image.save("TomCruise.jpg")
