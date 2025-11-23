# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


from textgen import bullet2text
from imggen import load_pipeline, generate_image_from_prompt
import time

bullets = [
"A futuristic city design is unveiled.",
"Renewable energy powers entire infrastructure.",
"Vertical gardens enhance urban greenery.",
"Automated transport reduces traffic congestion.",
"Smart homes adjust to environmental conditions.",
"AI manages resource distribution efficiently.",
"Public spaces foster community engagement.",
"Sustainability initiatives ensure long-term viability.",
"Advanced waste management reduces pollution.",
"The city sets a model for global urban development."
]

n_words = 250

input = {"n_words": n_words, "bullets": bullets}
prompt = "A hyper-realistic portrait of an elderly woman with silver hair and piercing green eyes, deep wrinkles on her face, soft lighting creating a dramatic effect, 85mm lens, cinematic quality."
pipe = load_pipeline()
start = time.time()
# output = bullet2text(input, model_name="llama3.2")
image = generate_image_from_prompt(pipe, prompt, 512, 512, num_inference_steps = 15, seed=24)
time_taken = time.time() - start

print(time_taken)
