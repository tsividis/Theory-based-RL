"""
utils.py
----------
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from copy import deepcopy
import time
import os
import sys
import math

# Third party
from absl import flags
import cv2
import imageio
import numpy as np
from tqdm import tqdm
from IPython import embed
import numpy as np
from PIL import Image, ImageSequence

FLAGS = flags.FLAGS
filename = "perception/tmp/{}_{}.png"

def simple_copy(obj):
    '''
        Lightweight version of deepcopy (much, much faster). It supports
        dictionaries, arrays, numpy types and some basic types like int, bool, str,
        tuple and floats.
    '''
    if type(obj) == dict:
        out = dict().fromkeys(obj)
        for key, value in obj.iteritems():
            out[key] = simple_copy(value)
    elif type(obj) == list:
        out = []
        for value in obj:
            out.append(simple_copy(value))
    elif type(obj) in [np.ndarray, np.bool_, np.float64]:
        out = np.copy(obj)
    elif type(obj) in [int, bool, str, tuple, float]:
        out = obj
    elif obj is None:
        out = obj
    else:
        raise Exception('Wrong type ' + str(type(obj)))
    return out

def arreq_in_list(myarr, list_arrays):
    return next((True for elem in list_arrays if np.array_equal(elem, myarr)), False)


def mask_img(img, mask_color, foreground=False):
    """Create masked image using with a single color reference.

    Args:
        img (ndarray): 3D array that contains an image.
        mask_color (tuple): RGB values of color to remove.
        foreground (bool, optional): Invert if removing elements of foreground. Defaults to False.

    Returns:
        ndarray: 3D array that contains masked image.
    """
    mask = cv2.inRange(img, mask_color, mask_color)
    return cv2.bitwise_and(img, img, mask=mask if foreground else 255 - mask)


def infer_background(trajectory):
    """Infer the color of the background of an image.

    Args:
        trajectory (list): list of images.

    Returns:
        tuple: RGB values of background color.
    ----------
    TODO: We only need a single image.
    """
    # Find the most common color in the first frame
    a = trajectory[0]
    a2D = a.reshape(-1, a.shape[-1])
    col_range = (256, 256, 256)  # generically : a2D.max(0)+1
    a1D = np.ravel_multi_index(a2D.T, col_range)
    most_common_color = np.unravel_index(np.bincount(a1D).argmax(), col_range)
    return most_common_color


def open_gif(filename):
    gif = imageio.mimread(filename)
    nums = len(gif)
    logging.info("Total {} frames in the gif!".format(nums))
    imgs = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in gif]
    return imgs


def create_gif(game_name, n):
    images = []
    _images = []
    filename = "perception/tmp/{}/classes/{}_{}.png"

    logging.info('Saving images out to {}'.format(filename.format(game_name, game_name, '[timestep]')))
    for i in tqdm(range(n)):
        _images.append(imageio.imread(filename.format(game_name, game_name, i)))
        images.append(Image.open(filename.format(game_name, game_name, i)))


def create_gif_from_files(files, game):
    images = []
    outpath = "experiments/{}/{}/{}/{}/".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)
    if not os.path.exists(outpath):
        os.makedirs(outpath)
    destination_name = outpath + "perception_{}.gif".format(FLAGS.experiment_id)

    if not os.path.exists(outpath):
        os.makedirs(outpath)

    for filename in files:
        images.append(imageio.imread(filename))
    imageio.mimsave(destination_name, images)


def display_image(image, filename='./perception/tmp/test.png'):
    imageio.imsave(filename, np.array(image).astype(np.uint8))

def truncate(number, decimals=5):
    """Returns a value truncated to a specific number of decimal places.
    """
    if not isinstance(decimals, int):
        raise TypeError("decimal places must be an integer.")
    elif decimals < 0:
        raise ValueError("decimal places has to be 0 or more.")
    elif decimals == 0:
        return math.trunc(number)

    # embed()
    factor = 10.0 ** decimals
    return math.trunc(number * factor) / factor

"""
How to use GIF stiching.
----------

>>> gifs = ['gif0.gif', 'gif1.gif']
>>> stich_gifs(gifs, , filename="meme", path="somewhere")

"""

def stich_gifs(gifs, **kwargs):
    """Stich N gifs horizontally.

    Args:
        gifs (list): list of paths to gif to stich up.
        **filename (string): gif filename.
        **path (string): desired location to save gif.
    Raises:
        ValueError: Gifs are not the same size.
    """
    # verify list is not empty
    assert gifs, "Empty list of gifs, give me something! :)"

    # open gifs and transform to PIL ImageSequences
    _gifs = [_gif_to_img(gif) for gif in gifs]

    # evaluate gif size
    it = iter(_gifs)
    gif_size = len(next(it))
    if not all(len(l) == gif_size for l in it):
        raise ValueError("Gifs are not the same size!")

    # create grid-gif
    grid_gif = []
    for i in range(gif_size):
        images = [gif[i] for gif in _gifs]
        grid = _stich_images(images)
        grid_gif.append(grid)

    # write
    _img_to_gif(grid_gif, **kwargs)


def _gif_to_img(gif):
    """Convert gif into an sequence of Images (PIL).

    Args:
        gif_path: path to gif.
    Return:
        Sequence of PIL images contained in GIF.
    """
    return [deepcopy(frame) for frame in ImageSequence.Iterator(Image.open(gif))]


def _stich_images(images):
    """Stich single horizontally.

    Args:
        images: list of PIL images.
    Return:
        Single image that contains images stiched together.
    """
    # get single image dimensions
    widths, heights = zip(*(i.size for i in images))

    # get final image dimensions
    total_width = sum(widths)
    max_height = max(heights)

    # create grid image
    grid = Image.new("RGB", (total_width, max_height))

    # stich together
    x_offset = 0
    for img in images:
        grid.paste(img, (x_offset, 0))
        x_offset += img.size[0]

    return grid


def _img_to_gif(images, **kwargs):
    """Create gif with sequence of PIL images.

    Args:
        images (list): list of PIL images.
    Returns:
        Write .gif created of images in location = path/filename.
    """
    # update given keyword arguments
    filename = "sample" if "filename" not in kwargs else kwargs["filename"]
    path = "out/" if "path" not in kwargs else kwargs["path"]

    # create output directory
    if not os.path.exists(path):
        os.makedirs(path)

    # output file location
    out = "{}/{}.gif".format(path, filename)

    # write gif
    images[0].save(out, save_all=True, append_images=images[1:], loop=0)


def rgb2hsv(r, g, b):
    r, g, b = r/255.0, g/255.0, b/255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    df = mx-mn
    if mx == mn:
        h = 0
    elif mx == r:
        h = (60 * ((g-b)/df) + 360) % 360
    elif mx == g:
        h = (60 * ((b-r)/df) + 120) % 360
    elif mx == b:
        h = (60 * ((r-g)/df) + 240) % 360
    if mx == 0:
        s = 0
    else:
        s = df/mx
    v = mx
    return h, s, v

def hsv2rgb(h, s, v):
    h = float(h)
    s = float(s)
    v = float(v)
    h60 = h / 60.0
    h60f = math.floor(h60)
    hi = int(h60f) % 6
    f = h60 - h60f
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    r, g, b = 0, 0, 0
    if hi == 0:
        r, g, b = v, t, p
    elif hi == 1:
        r, g, b = q, v, p
    elif hi == 2:
        r, g, b = p, v, t
    elif hi == 3:
        r, g, b = p, q, v
    elif hi == 4:
        r, g, b = t, p, v
    elif hi == 5:
        r, g, b = v, p, q
    r, g, b = int(r * 255), int(g * 255), int(b * 255)
    return r, g, b




# Test
# ----------
if __name__ == "__main__":
    game_name = "SpaceInvaders"
    create_gif(game_name, 50)

    # Test: stich all gif in current directory into single gif
    # gifs = []
    # for file in os.listdir():
    #     if file.endswith(".gif"):
    #         gifs.append(os.path.join(file))
    # stich_gifs(gifs,  filename="meme", path="somewhere")
