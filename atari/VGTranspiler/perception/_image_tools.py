from collections import defaultdict
from scipy.ndimage.measurements import label as scipy_label
from scipy.ndimage.measurements import center_of_mass
from scipy.ndimage.filters import maximum_filter

import numpy as np
import imageio
import logging
import matplotlib.pyplot as plt
import random
import pickle
import os


def erase_background_pixels(images):
    """
    Find pixels that never change and replace them with the background color.

    Parameters
    ----------
    images : np.ndarray

    Returns
    -------
    new_images : np.ndarray
    """
    logging.info("Erasing background pixels")

    base_img = images[0]
    static_cells = np.ones(base_img.shape[:2], dtype=bool)

    for img in images[1:]:
        static_cells &= np.all(base_img == img, axis=2)

    new_images = []

    color_to_count = defaultdict(int)
    for img in images:
        for r in range(img.shape[0]):
            for c in range(img.shape[1]):
                color = tuple(img[r, c])
                color_to_count[color] += 1
    background_color = max(color_to_count, key=color_to_count.get)

    for img in images:
        new_image = img.copy()
        new_image[static_cells] = background_color
        new_image[(new_image[:, :, 0] == background_color[0]) & \
                  (new_image[:, :, 1] == background_color[1]) & \
                  (new_image[:, :, 2] == background_color[2])] = (0, 0, 0)
        new_images.append(new_image)

    return new_images

def group_pixels_by_color(imgs, _original_imgs):
    """
    Convert an RGB array into a 2D array of the same height and width with
    discrete entries indicating unique colors.

    Parameters
    ----------
    imgs : np.ndarray

    Returns
    -------
    all_grouped_pixels : np.ndarray
    """
    logging.info("Grouping pixels by color")

    all_grouped_pixels = []
    for img in imgs:
        unique_colors = [tuple(c) for c in np.unique(img.reshape((-1, 3)), axis=0)]
        grouped_pixels = np.zeros(img.shape[:2], dtype=np.int64)

        for r in range(img.shape[0]):
            for c in range(img.shape[1]):
                color = tuple(img[r, c])
                color_idx = unique_colors.index(color)
                grouped_pixels[r, c] = color_idx

        all_grouped_pixels.append(grouped_pixels)
    return np.array(all_grouped_pixels)

def find_connected_components(all_grouped_pixels, _original_imgs):
    """
    Parameters
    ----------
    all_grouped_pixels : np.ndarray
        See group_pixels_by_color.

    Returns
    -------
    all_component_labels : np.ndarray
    """
    logging.info("Finding connected components")

    all_component_labels = []

    for grouped_pixels in all_grouped_pixels:
        structure = np.ones((3, 3), dtype=np.int)
        component_labels = np.zeros_like(grouped_pixels)
        label_counter = -1

        for label in np.unique(grouped_pixels):
            binary_map = (grouped_pixels == label)
            output, ncomponents = scipy_label(binary_map, structure)
            output += label_counter
            component_labels[binary_map] = output[binary_map]
            label_counter = np.max(output)

        all_component_labels.append(component_labels)

    return np.array(all_component_labels)

def find_component_centers(all_component_labels):
    """
    Parameters
    ----------
    all_component_labels : np.ndarray
        See find_connected_components.

    Returns
    -------
    all_component_centers : np.ndarray
    """
    logging.info("Finding component centers")

    all_component_centers = []

    for component_labels in all_component_labels:
        centers = np.zeros_like(component_labels)
        unique_labels = np.unique(component_labels)
        np.random.shuffle(unique_labels) # For visualization purposes
        for idx, label in enumerate(unique_labels):
            x, y = center_of_mass(component_labels == label)
            r, c = int(x + 0.5), int(y + 0.5)
            centers[r, c] = idx + 1
        all_component_centers.append(centers)

    return np.array(all_component_centers)

def scale_image(img, scale):
    """
    Parameters
    ----------
    img : np.ndarray
    scale : int

    Returns
    -------
    scaled_img : np.ndarray
    """
    if len(img.shape) == 2:
        return img.repeat(scale, axis=0).repeat(scale, axis=1)
    assert len(img.shape) == 3 and img.shape[2] == 3
    return img.repeat(scale, axis=0).repeat(scale, axis=1)


def upsample(img, factor):
    """
    Parameters
    ----------
    img : np.ndarray
    factor : int

    Returns
    -------
    img : np.ndarray
    """
    if len(img.shape) == 2:
        return maximum_filter(img, factor)
    return maximum_filter(img, (factor, factor, 1))

colors = {}
def colorize_2d_arr(arr):
    """
    Parameters
    ----------
    arr : np.ndarray

    Returns
    -------
    colorized_arr : np.ndarray
    """
    colored_arr = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    for idx in np.unique(arr):
        if idx <= 0:
            colors[idx] = (0, 0, 0)
        if idx not in colors:
            thresh = 200
            while True:
                color_candidate = np.random.randint(100, 255, size=3)
                dists = [ np.sum(np.abs(np.subtract(c, color_candidate))) > thresh for c in colors.values()]
                if np.all(dists):
                    colors[idx] = color_candidate
                    break
                thresh -= 5
        colored_arr[arr == idx] = colors[idx]
    return colored_arr