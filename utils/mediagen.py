# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import imggen
import textgen

def generate_media(json_dict, pipe ):
    """
    Generate media from a JSON dictionary

    Args:
        json_dict: Dictionary containing fields for generating images and text.
        data_dir: String for the path to save resources to.

    Returns:
        None
    """
    if json_dict["media_type"] == "img":
        width = json_dict["data"]["width"] -json_dict["data"]["width"] % 16
        height = json_dict["data"]["height"] - json_dict["data"]["height"] % 16
        return imggen.generate_image_from_prompt(pipe, json_dict["data"]["prompt"], width, height)
        # return imggen.text2im(json_dict["data"])
    elif json_dict["media_type"] == "text":
        return textgen.bullet2text(json_dict["data"])
    else:
        print("Error: Invalid media type.")
        return None
    