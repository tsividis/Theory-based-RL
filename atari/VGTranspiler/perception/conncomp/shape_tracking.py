"""
shape_tracking.py
----------
The objective of this file is manage shape tracking through an atari game. The
perception pipeline takes in an images and returns a dict that contains
the objects identified in the game with their respective properties.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import argparse
from collections import defaultdict, Counter
from math import copysign, log
import pickle
import os
import argparse
from IPython import embed
import sys

# Third party
from absl import logging
from absl import flags
import cv2
import gym
import ipdb
import matplotlib
# matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import KDTree

# Local
from perception.utils import collect_video, str2bool
from perception.conncomp.utils import (
    mask_img,
    infer_background,
    open_gif,
    create_gif,
    arreq_in_list,
)
from perception.conncomp.image_processing import (
    game_names,
    gif_filename,
    parse_img,
    create_hue_dictionary,
    color_image,
)

"""
usage: --game_name SpaceInvaders --new_trajectory False --num_timesteps 50

"""
seed = 0
M = 1e2
relative_centroid_weight = 10
timestep_penalty = 1
cwd = os.getcwd()


def create_sprite_counter(converted_trajectory):
    """Create color and grayscale sprite counter."""
    color_sprite_counter = Counter()
    grayscale_sprite_counter = Counter()
    hashes_to_sprites = dict()
    for timestep in converted_trajectory:
        for obj_id, obj in timestep.iteritems():
            sprite = obj["sprite_within_bounding_box"]
            color_hash = str(sprite)
            if color_hash not in hashes_to_sprites:
                hashes_to_sprites[color_hash] = sprite
            color_sprite_counter[color_hash] += 1
            grayscale_sprite = np.max(sprite != 0, axis=2).astype(int)
            grayscale_sprite_counter[str(grayscale_sprite)] += 1
    for hsh, count in color_sprite_counter.items():
        hashes_to_sprites[hsh] = (hashes_to_sprites[hsh], count)
    return color_sprite_counter, grayscale_sprite_counter, hashes_to_sprites


def convert_xy(x, y, max_x, max_y):
    """
    TODO
    """
    assert x < max_x
    assert y < max_y

    new_x = x - max_x / 2
    new_y = (max_y - y) - max_y / 2
    return new_x, new_y


def convert_trajectory(trajectory, imgs):
    """
    TODO
    """
    # masked_img = mask_img(img, bg, foreground=True)
    new_trajectory = []
    img_height, img_width = imgs[0].shape[:2]
    for img, timestep in zip(imgs, trajectory):
        new_timestep = {}
        for obj_id, obj in timestep.iteritems():
            new_obj = {}
            mask = cv2.inRange(obj["segmented_image"], 255, 255)
            masked_img = cv2.bitwise_and(img, img, mask=mask)
            old_bbox = obj["bounding_box"]
            sprite_within_bounding_box = masked_img[
                old_bbox[1] : old_bbox[1] + old_bbox[3],
                old_bbox[0] : old_bbox[0] + old_bbox[2],
            ]
            sprite_within_bounding_box = sprite_within_bounding_box.transpose((1, 0, 2))
            sprite_within_bounding_box = np.flip(sprite_within_bounding_box, axis=1)
            new_obj["sprite_within_bounding_box"] = sprite_within_bounding_box

            # get image dimensions
            # center centroids and bounding boxes
            old_centroid = obj["centroid"]
            new_obj["centroid"] = convert_xy(
                *old_centroid, max_x=img_width, max_y=img_height
            )
            new_bbox_coordinates = convert_xy(
                *old_bbox[:2], max_x=img_width, max_y=img_height
            )

            new_obj["bounding_box"] = np.array(
                [
                    new_bbox_coordinates[0],
                    new_bbox_coordinates[1],
                    old_bbox[2],
                    old_bbox[3],
                ]
            )
            new_obj["velocity"] = obj["velocity"]

            new_timestep[obj_id] = new_obj
        new_trajectory.append(new_timestep)

    return new_trajectory


def create_timestep(segment_dict, previous_timestep=None):
    """Create object information dictionary for a single frame.

    Args:
        segment_dict (dict): contains labels associated to image with segmented object.
        previous_timestep (dict, optional): Previous timestep information. Defaults to None.

    Returns:
        dict: with object labels associated to object informative dictionary (obj_timestep) that
            contains: segmented_image, bounding_box, centroid and velocity.
    ----------
    TODO: use create moment function, we could not duplicate moment computation.
    """
    new_timestep = {}
    for obj_id, masked_segment in segment_dict.items():
        obj_timestep = {}

        # compute segmented image
        # XXX: Seems like masked_segment is the same as binary_label_segment.
        #   Make sure to segmentation was done correctly?
        _, binary_label_segment = cv2.threshold(
            masked_segment, 127, 255, cv2.THRESH_BINARY
        )
        obj_timestep["segmented_image"] = binary_label_segment

        # compute centroid
        moments = cv2.moments(masked_segment)
        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]
        obj_timestep["centroid"] = np.array([centroid_x, centroid_y])

        # compute velocity
        obj_timestep["velocity"] = None
        if previous_timestep is not None and obj_id in previous_timestep:
            obj_timestep["velocity"] = (
                obj_timestep["centroid"] - previous_timestep[obj_id]["centroid"]
            )

        # compute bounding box
        converted_binary = np.uint8(masked_segment)
        contours, _ = cv2.findContours(
            converted_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        contours_poly = cv2.approxPolyDP(contours[0], 3, True)
        bbox = cv2.boundingRect(contours_poly)
        obj_timestep["bounding_box"] = bbox

        # store obj_timestep with the label as key
        new_timestep[obj_id] = obj_timestep

    return new_timestep


def create_moments(segmented_image):
    """Create data structure with object's moments information.

    Args:
        segmented_image (ndarray): 2D array that pixel-wise object labels.

    Returns:
        ndarray: 2D array with object moment information.
            shape = (num_objects x num_data_points_moments)
    """
    M = 1e2 # TODO: figure out.
    # get number of objects
    n_labels = np.max(segmented_image)
    # data structure to manage each objects moments (9 moments)
    label_to_moment = M * np.ones((n_labels + 1, 9))

    for label in range(1, n_labels + 1):
        # convert pixel-values of single object to white. Everything else black.
        label_segment = 255 * np.float32(segmented_image == label)
        # XXX: Seems like label_segment is the same as binary_label_segment.
        #   Make sure to segmentation was done correctly?
        _, binary_label_segment = cv2.threshold(
            label_segment, 127, 255, cv2.THRESH_BINARY
        )
        # get moments of image
        moments = cv2.moments(binary_label_segment)
        # keep only the spatial moments
        hu_moments = cv2.HuMoments(moments)
        # get centroid coordinates
        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]
        # store array with moment information: 7 hu-moments and centroid position.
        label_to_moment[label] = np.concatenate(
            (hu_moments.flatten(), [centroid_x, centroid_y])
        )

    # standardize moment information.
    # XXX: where does the means and stds pickle come from?
    label_to_moment = (label_to_moment - moment_means) / moment_stds
    # scale back centroid coordinates.
    # TODO: Figure out how to adjust relative_centroid_weight.
    label_to_moment[:, -2:] = label_to_moment[:, -2:] * relative_centroid_weight
    # add 10th element (0) to moment info array.
    label_to_moment = np.hstack(
        (label_to_moment, np.zeros((label_to_moment.shape[0], 1)))
    )
    return label_to_moment


def update_label_to_moment(
    previous_label_to_moment,
    current_label_to_moment,
    kdtree,
    segmented_img,
    previous_segmented_dict,
):
    """
    Most important function yet.
    Update labels according to previously assigned labels. The objective of this
    function is to match objects from current frame to previous frame.

    Args:
        previous_label_to_moment (ndarray): previous with 2D array with object moment
            information.
        current_label_to_moment (ndarray): 2D array with object moment information.
        kdtree (obj): data structure that performs efficient distance computations.
        segmented_img (dict): 2D array with pixel-wise object labels.
        previous_segmented_dict (dict): previous frame 2D array with pixel-wise object
            labels.

    Returns:
        obj: kdtree
        ndarray: 1D array of indices
        ndarray: 2D array with object moment information.
        dict: 2D array that pixel-wise object labels.
    ----------
    TODO: Manage case where there two objects are found that "match".
    """
    # get distance and index of closest objects to each object in current frame.
    dist, ind = kdtree.query(current_label_to_moment, k=1)# TODO: pass a higher k.
    ind = ind[:, 0]
    ind_copy = np.copy(ind)

    segment_dict = {}

    new_label_to_moment = np.copy(previous_label_to_moment)

    for idx in range(len(previous_label_to_moment)):
        idx_match  = np.where(ind == idx)
        # reverse_idxs

        # an object was created
        if len(idx_match[0]) > 1:

            argmin_distances = np.argmin(dist[idx_match])
            old_object = idx_match[0][argmin_distances]
            new_label_to_moment[idx] = current_label_to_moment[old_object]

            segment_dict[idx] = 255 * np.float32(segmented_img == old_object)
            new_objects = np.delete(idx_match[0], argmin_distances)

            # keep a list of objects that were already assigned
            for new_object in new_objects:
                new_label_to_moment = np.vstack(
                    (new_label_to_moment, current_label_to_moment[new_object])
                )
                ind_copy[new_object] = len(new_label_to_moment) - 1
                segment_dict[len(new_label_to_moment) - 1] = 255 * np.float32(
                    segmented_img == new_object
                )

        elif len(idx_match[0]) == 0:
            # an object was destroyed or is in contact/occluded: copy previous moments
            # add a timestep
            # this temporal counter---what is the correct scaling?
            # my feeling is that we're overpenalizing time right now
            new_label_to_moment[idx][-1] += timestep_penalty

        else:
            new_label_to_moment[idx] = current_label_to_moment[idx_match[0][0]]
            segment_dict[idx] = 255 * np.float32(segmented_img == idx_match[0][0])

    # TODO: create a predicted_label_to_moment
    # predicted_label_to_moment = new_label_to_moment
    # predicted_label_to_moment[:, :-2] += velocities
    # new_kdtree = create_kdtree(predicted_label_to_moment)
    new_kdtree = create_kdtree(new_label_to_moment)

    return new_kdtree, ind_copy, new_label_to_moment, segment_dict


def create_kdtree(label_to_moment):
    kdtree = KDTree(label_to_moment, leaf_size=8)
    return kdtree


def run_perception(imgs, game_name, create_gifs=True):
    """Process a collection of images.

    Args:
        imgs (list): list of images (np.ndarray).

    Returns:
        list: trajectory. List of timesteps information dict.
    """
    trajectory = []
    new_imgs = []
    # infer background from image: most common pixel color.
    bg = infer_background(imgs) # tuple
    # mask image with background color.
    # HACK(GENERAL: Hard coding - Screen size)
    masked_img = mask_img(imgs[0], bg) # shape: (210, 160, 3)
    # transform image to label map.
    segmented_img = parse_img(img=masked_img) # shape: (210, 160, 1)
    # get object's moment information.
    # TODO: change_name?
    previous_label_to_moment = create_moments(segmented_img)
    # create data structure to compute distance between object in frame_t and
    # object in frame_t-1.
    kdtree = create_kdtree(previous_label_to_moment)
    # create hue map for labels
    label_to_hue = create_hue_dictionary()
    # get number of objects identified.
    n_labels = np.max(segmented_img)
    # XXX: dunno
    # object_identity_list = np.arange(n_labels + 1)

    # For first frame, associate label to image with segmented object
    initial_segment_dict = {
        label: 255 * np.float32(segmented_img == label) for label in range(n_labels + 1)
    }
    # add first frame info_dict to trajectory
    trajectory.append(create_timestep(initial_segment_dict))

    # save reconstructed images with colored objects.
    outpath = "perception/tmp/" + game_name + "/instances"
    if not os.path.exists(outpath):
        os.makedirs(outpath)
    new_imgs.append(
        color_image(
            trajectory[-1],
            # initial_segment_dict,
            label_to_hue,
            save_name="{}/{}_{}.png".format(outpath, game_name, 0),
        )
    )

    # process all imgs[1:]
    previous_segmented_img = segmented_img
    for idx, img in tqdm(enumerate(imgs[1:])):
        masked_img = mask_img(img, bg)
        segmented_img = parse_img(img=masked_img,)
        current_label_to_moment = create_moments(segmented_img)
        (
            kdtree,
            indices,
            previous_label_to_moment,
            segment_dict,
        ) = update_label_to_moment(
            previous_label_to_moment,
            current_label_to_moment,
            kdtree,
            segmented_img,
            initial_segment_dict, #NOTE: should be previous_segmented_img?
        )
        # add timestep to trajectory
        trajectory.append(create_timestep(segment_dict))
        # save reconstructed images with colored objects.
        new_imgs.append(
            color_image(
                trajectory[-1],
                # segment_dict,
                label_to_hue,
                save_name="{}/{}_{}.png".format(outpath, game_name, idx + 1),
            )
        )
        # compute previous segmented image?
        previous_segmented_img = np.uint8(
            [[indices[pixel] for pixel in x] for x in segmented_img]
        )
    if create_gifs:
        create_gif(game_name, len(imgs))

    return trajectory


# Test
# -------------
def main(argv):
    # 1. Define arguments
    parser = argparse.ArgumentParser(description="ID and track objects in images")
    parser.add_argument("--game_name", type=str, default="Freeway", help="game name")
    parser.add_argument("--num_timesteps", type=int, default=50, help="num timesteps")
    parser.add_argument(
        "--new_trajectory", type=str2bool, default=False, help="new_trajectory"
    )
    args = parser.parse_args()
    num_timesteps = args.num_timesteps
    game_name = args.game_name
    new_trajectory = args.new_trajectory
    gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"

    # 2. Have we already recorded this game before?
    # NO: instantiate gym environment and record random policy.
    # YES: open gif that contains image recording of game play.
    if new_trajectory:
        logging.info("Collecting new trajectory")
        env = gym.make("{}-v0".format(game_name))
        imgs, _, _ = collect_video(env, num_timesteps=num_timesteps, seed=seed)
    else:
        logging.info("Using old trajectory")
        imgs = open_gif(gif_filename.format(game_name))

    # 3. run perception
    trajectory = run_perception(imgs, game_name)

    # 4. convert trajectories
    new_trajectory = convert_trajectory(trajectory, imgs)

    # 5. create sprite counters
    color_sprite_counter, grayscale_sprite_counter, hashes_to_sprites = create_sprite_counter(new_trajectory)

if __name__ == "__main__":
    main(sys.argv)

# game_name = 'SpaceInvaders'
# gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"
# # imgs = open_gif(gif_filename.format(game_name))

# num_timesteps=50

## Collect raw data
# note: env.observation_space = Box(210, 160, 3): a 210x160x3 image
# env = gym.make("{}-v0".format(game_name))
# imgs, _ = collect_video(env, num_timesteps=num_timesteps, seed=seed)

# trajectory = run_perception(imgs)
