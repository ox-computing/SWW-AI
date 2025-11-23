# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


#Takes an input dictionary with fields:
#bullets: a list of strings, each string is a bullet point
#n_words: an integer, the desired length of the output text in words
#Returns a string, the generated text

import requests
import re

def bullet2text(input, model_name = "deepseek-r1:8b"):
    url = "http://localhost:11434/api/generate"
    model = "deepseek-r1:8b" 
    headers = {
    "Content-Type": "application/json",
    } 


    prompt = "Expand the following bullet points into a well-structured, coherent paragraph of exactly {n} words. Ensure that the paragraph logically connects the points, provides additional context where necessary, and maintains fluency without unnecessary repetition or fluff. Stick closely to the original meaning. The points are: ".format(n = input["n_words"])

    for bullet in input["bullets"]:
        prompt += bullet + " "
    
    data = {
    "model": model,
    "prompt": prompt,
    "stream": False,
    }
    print("Sent Prompt: " + prompt)
    response = requests.post(url, json = data, headers = headers).json()["response"]
    if response[:7] != "<think>":
        print("Error:  no think")
    else:
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).lstrip()
        return response


# bullets = [
#         "A new space telescope was successfully launched into orbit.",
#         "It is designed to study exoplanets and distant galaxies.",
#         "The telescope features a state-of-the-art infrared imaging system.",
#         "Scientists expect it to provide insights into the origins of the universe.",
#         "Its first images will be released to the public next month.",
#         "Astronomers are eager to analyze data that could reshape current theories."
#     ]
# n_words = 100
# input = {"n_words": n_words, "bullets": bullets}
# output = bullet2text(input, model_name="llama3.2")
# print(output)
# print((len(output.split()) - n_words) * 100/n_words)