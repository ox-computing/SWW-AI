# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from diffusers import DiffusionPipeline
import torch

pipe = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell",text_encoder=None,
    text_encoder_2=None, torch_dtype = torch.float16)

pipe.enable_attention_slicing()
pipe.to("mps")


prompt = "A watercolour landscape painting of the sunset over the english countryside"
out = pipe(
    prompt=prompt,
    guidance_scale=0.,
    height=256,
    width=256,
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
out.save("image.png")