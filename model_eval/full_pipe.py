# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


from im2text import im2text
from text2im import text2im

def full_pipe(image_dir, save_dir):
    data = im2text(image_dir)
    text2im(data, save_dir)


if __name__ == '__main__':
    image_dir = 'imgs'
    save_dir = 'generated_images'
    full_pipe(image_dir, save_dir)

    