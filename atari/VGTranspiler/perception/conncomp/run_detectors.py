from absl import app
from absl import flags
from absl import logging

# NOTE(JP): need this code block for running debugger.
import sys
sys.path.append("/Users/j/repos/tbrl/VGTranspiler")

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.neighbors import KDTree
from math import copysign, log
# import pickle
import cPickle as pickle
import gym
import os
import argparse
from IPython import embed
import pprint
import xxhash
from collections import defaultdict, OrderedDict
import json
import copy

from perception.conncomp.tracker import Tracker
from perception.utils import collect_video, str2bool
from perception.conncomp.utils import mask_img, infer_background, open_gif, create_gif, display_image, hsv2rgb
from perception.conncomp.shape_tracking import run_perception, convert_trajectory, create_sprite_counter
from perception.conncomp.interpolation import trajectory_interpolation_and_extrapolation
from inference.detection_engine import conduct_inference, run_inference
from inference.detection_inference.rules_theory import Rules_Theory
from inference.inference_engine import InferenceEngine
from perception.conncomp.image_processing import (
    create_hue_dictionary,
    color_image,
)

from EMPA import EMPA



flags.DEFINE_string("game_name", "SpaceInvaders", "Name of game executed.")
flags.DEFINE_list("class_ids", [], "Subset of classes for which to run controller search (eventually inference) name of classes executed." )
flags.DEFINE_list("custom_policy", [], "custom key sequence for gym player" )
flags.DEFINE_boolean("enforce_single_keyboard", False, "If property detector needs to be constrained to select only one keyboard controlled class")
flags.DEFINE_boolean("mean_cooldown", True, "True if we want to take mean cooldown value for Walker controllers. False if we require search over all observed cooldowns")
flags.DEFINE_list("record_windows", [], "window numbers in sah to record")
flags.DEFINE_boolean("cache", True, "(dev-only) Indicate whether we want to use cached SAH.", short_name="c")

# Display flags
# -----
# TODO: eventually move.
flags.DEFINE_list("resolution", ["480", "640"],
                  "Screen Resolution.", short_name="s")
flags.DEFINE_integer("framerate", 60, "Framerate (FPS).", short_name="fr")
flags.DEFINE_boolean(
    "fullscreen", False, "Set display mode to full screen.", short_name="f"
)
flags.DEFINE_boolean("doublebuf", False,
                     "Allow double buffering.", short_name="db")
flags.DEFINE_boolean(
    "hwsurface", False, "Use hardware surface, only in fullscreen.", short_name="x"
)
flags.DEFINE_boolean("opengl", False, "Use OpenGL.", short_name="o")
flags.DEFINE_boolean("resizable", False,
                     "Make window resizable.", short_name="r")
flags.DEFINE_boolean(
    "noframe", False, "Display window will have no border.", short_name="n"
)
flags.DEFINE_boolean("headless", False, "Run the engine without a screen.")
# flags.DEFINE_boolean("debug", False, "Enable debugger tools.")
flags.DEFINE_boolean("AppleMagnifiedMode", None,
                     "Boost perfomance on retina displays.")
flags.DEFINE_boolean("debug", False, "Enable debugger tools.")
flags.DEFINE_string("record", None, "If provided, record to this filepath.")
FLAGS = flags.FLAGS


def hash_image(image1):
    return str(image1)

## sprite_counter right now maintains how many times we've seen a particular sprite, independently of which object we've assigned it to.
## also sprite counter right now is calculated after-the-fact on all of the timesteps, so checking its contents at t=1 is cheating; you won't have that info when you actually make that decision at t=1.

def analyze_sprite_views(trajectory, sprite_counter):
    """(DEPRECATED)
    returns:
    {id: {
            hash:counts,
            hash:counts,
    }}
    for each id returned by perception
    """
    object_view_dict = defaultdict(dict)
    for timestep in trajectory:
        for id, obj in timestep['objects'].items():
            obj_string = hash_image(obj['sprite_within_bounding_box'])
            object_view_dict[id][obj_string] = sprite_counter[obj_string]

    return object_view_dict

def filter_by_std(num_appearances, num_deviations=1):
    """(DEPRECATED)
    """
    if len(num_appearances)==1:
        return num_appearances
    half_std = num_deviations * (np.std(num_appearances) / 2.)
    mean = np.mean(num_appearances)
    bottom = mean - half_std
    return [n for n in num_appearances if bottom<=n]

def return_allowable_views(trajectory, sprite_counter):
    """(DEPRECATED)
    filters out outlier views
    """
    object_view_dict = analyze_sprite_views(trajectory, sprite_counter)

    allowable_views = defaultdict(list)
    for k,v in object_view_dict.items():
        allowable_values = filter_by_std(v.values())
        object_view_dict[k] = allowable_values
        # print k, v.values(), allowable_values
        allowable_views[k] = [hsh for hsh,count in v.items() if count in allowable_values]

    return allowable_views

def construct_classes(trajectory, sprite_counter):
    """(DEPRECATED)
    """

    sprite_dict = defaultdict(list)
    all_sprites_dict = defaultdict(list)
    ## only add commonly-occurring views
    allowable_views = return_allowable_views(trajectory, sprite_counter)
    for timestep in trajectory:
        for id, obj in timestep['objects'].items():
            obj_string = hash_image(obj['sprite_within_bounding_box'])
            if obj_string not in all_sprites_dict[id]:
                all_sprites_dict[id].append(obj_string)
            if obj_string in allowable_views[id]:
                sprite_dict[id].append(obj_string)
            # if sprite_counter[obj_string] > 2:
                # sprite_dict[id].append(obj_string)


    ## One unique class for each set of commonly-occuring views
    hash_map = defaultdict(list)

    for id, img_arr in sprite_dict.items():
        img_tup = tuple(sorted(map(lambda img: hash_image(img), img_arr)))
        hash_map[img_tup].append(id)

    object_to_class = {}
    class_to_object = defaultdict(list)
    for i, hash in enumerate(hash_map.keys()):
        for id in hash_map[hash]:
            object_to_class[id] = i
            class_to_object[i].append(id)

    return object_to_class, class_to_object, all_sprites_dict

def choose_objects_to_omit():
    print "Function choose_objects_to_omit() not implemented!"
    ## TODO: Once you have Shape objects, use those to search for ones that don't occur frequently enough
    # objects_to_omit = [108, 109, 110, 111, 112, 113, 114]
    objects_to_omit = []
    return objects_to_omit

def save_images_with_class(trajectory, object_to_class, label_to_hue, game_name, outpath, class_labels=False, objects_to_omit=[]):
    new_imgs = []
    print "Saving a trajectory out to {}".format(outpath)
    for i in tqdm(range(len(trajectory))):
        new_imgs.append(
            color_image(
                trajectory[i],
                label_to_hue,
                save_name="{}/{}_{}.png".format(outpath, game_name, i),
                class_labels=False,
                object_to_class=object_to_class,
                objects_to_omit=objects_to_omit,
            )
        )

    # create_gif(game_name, len(trajectory))

def get_segmented_image(bounding_box, cropped_image, img_w, img_h):
    """Draw cropped image in position specified by bounding box in full size frame.

    Args:
        bounding_box (tuple): bounding box with information about where to draw
            cropped_image.
        cropped_image (ndarray): 2D array with image to be drawn.
        img_w (int): width of output image.
        img_h (int): height of output image.

    Returns:
        ndarray: 2D with segmented image.
        tuple: new bounding box
    """
    # if bounding_box == (213, 129, 2, 2):
    #     embed()
    # HACK(GENERAL: Hard coding - Screen Size)
    PADDING = 800
    padded_segmented_image = np.zeros([img_h + 2 * PADDING, img_w + 2 * PADDING])
    x, y, w, h = bounding_box
    padded_segmented_image[y+PADDING:y+h+PADDING, x+PADDING:x+w+PADDING] = cropped_image
    segmented_image = padded_segmented_image[PADDING: img_h + PADDING, PADDING: img_w + PADDING]

    if x < 0 and x + w >= 0:
        x = 0
        w -= (0 - x)
    if x < img_w and x + w >= img_w:
        w -= (x + w - img_w)
    if y < 0 and y + h >= 0:
        y = 0
        h -= (0 - y)
    if y < img_h and y + h >= img_h:
        h -= (y + h - img_h)

    in_image = (x >= 0) and (x + w < img_w) and (y >= 0) and (y + h < img_h)
    if not in_image:
        # logging.info("NOT IN IMAGE: {}, img_w: {}, img_h: {}".format(bounding_box, img_w, img_h))
        return None, None

    return segmented_image, (x, y, w, h)

def old_trajectory_interpolation(trajectory):
    """(DEPRECATED) moved to interpolation.py
    Interpolate and extrapolate trajectory.

    Interpolation:
        When an object goes missing for a few timesteps, blinks out of screen,
        interpolate using the information from the last moment we saw the
        object as well as the next time we saw the object.
    Extrapolation:
        When an object disappears we extrapolate it's position for a N steps.

    Args:
        trajectory (list): state action history.

    Returns:
        list: trajectory with interpolation and extrapolation of objects in missing frames.
    """

    # FORMAT INPUT
    # -------
    # id -> [(timestep, obj)...]
    object_to_timesteps = defaultdict(list)
    for timestep in range(len(trajectory)):
        state = trajectory[timestep]['objects']
        for id, obj in state.items():
            object_to_timesteps[id].append((timestep, obj))

    object_to_interpolated_timesteps = defaultdict(list)
    for id, timestep_locations in object_to_timesteps.items():
        timesteps = list(map(lambda x: x[0], timestep_locations))
        # if timesteps == list(range(min(timesteps), max(timesteps)+1)):
        #     continue
        new_timestep_locations = []
        max_diff = 0
        # iterate over the TIMESTEPS we've seen OF a particular OBJECT.
        for i in range(len(timestep_locations)-1):
            t1, obj1 = timestep_locations[i]
            t2, obj2 = timestep_locations[i+1]

            new_timestep_locations.append((t1, obj1))
            x1, y1, w, h = obj1['bounding_box']
            x2, y2, _, _ = obj2['bounding_box']
            sprite = obj1['segmented_image'][y1:y1+h, x1:x1+w] # WE ALREADY HAVE THE SEGMENTED SPRITE IN PERCEPTION
            img_h, img_w = obj1['segmented_image'].shape

            x1, y1, w, h, x2, y2 = float(x1), float(y1), float(w), float(h), float(x2), float(y2)

            max_diff = max(max_diff, t2 - t1) # TEMPORAL DISTANCE

            # iterate over the missing timesteps
            for t in range(1, t2-t1):
                interpolated_bbox = [x1 + ((x2 - x1) * t / (t2 - t1)), y1 + ((y2 - y1) * t / (t2 - t1)), w, h]
                interpolated_bbox = tuple(map(lambda val: int(round(val)), interpolated_bbox))

                interpolated_centroid = np.array([interpolated_bbox[0] + (interpolated_bbox[2]/2),  interpolated_bbox[1] + (interpolated_bbox[3]/2)])

                # WARNING: copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
                # object sizes vary in the timesteps we're interpolating)
                new_obj = copy.deepcopy(obj1)
                new_obj['centroid'] = interpolated_centroid
                # logging.info("id: {} i: {} bbox: {}".format(id, i, interpolated_bbox))
                segmented_image, new_interpolated_bbox = get_segmented_image(interpolated_bbox, sprite, img_w, img_h)
                if new_interpolated_bbox == None:
                    continue
                new_obj['segmented_image'] = segmented_image
                new_obj['bounding_box'] = new_interpolated_bbox
                new_obj['existence_flag'] = 'interpolated'

                # save interpolated object for timestep where it wasn't seen
                new_timestep_locations.append((t1+t, new_obj))

        # add last seen view of object
        if len(timestep_locations) > 1:
            new_timestep_locations.append(timestep_locations[-1])

        max_diff = min(4, max_diff)

        # Extrapolate after end of objects:
        if len(new_timestep_locations) > 1:
            t1, obj1 = new_timestep_locations[-2]
            t2, obj2 = new_timestep_locations[-1]
            # logging.info("Extrapolate after {} {}".format(obj1['bounding_box'], obj2['bounding_box']))
            x1, y1, _, _ = obj1['bounding_box']
            x2, y2, w, h = obj2['bounding_box']
            sprite = obj2['segmented_image'][y2:y2+h, x2:x2+w]
            img_h, img_w = obj2['segmented_image'].shape

            x1, y1, w, h, x2, y2 = float(x1), float(y1), float(w), float(h), float(x2), float(y2)

            for t in range(1, max_diff):
                # NOTE: may be extrapolated beyond the ends of the screen
                interpolated_bbox = [x2 + ((x2 - x1) * t / (t2 - t1)), y1 + ((y2 - y1) * t / (t2 - t1)), w, h]
                interpolated_bbox = tuple(map(lambda val: int(round(val)), interpolated_bbox))

                interpolated_centroid = np.array([interpolated_bbox[0] + (interpolated_bbox[2]/2),  interpolated_bbox[1] + (interpolated_bbox[3]/2)])

                # WARNING: copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
                # object sizes vary in the timesteps we're interpolating)
                new_obj = copy.deepcopy(obj1)
                new_obj['centroid'] = interpolated_centroid
                # logging.info("Extrapolate after id: {} i: {} bbox: {}".format(id, i, interpolated_bbox))
                segmented_image, new_interpolated_bbox = get_segmented_image(interpolated_bbox, sprite, img_w, img_h)
                if new_interpolated_bbox == None:
                    continue
                new_obj['segmented_image'] = segmented_image
                new_obj['bounding_box'] = new_interpolated_bbox
                new_obj['existence_flag'] = 'extrapolated'

                new_timestep_locations.append((t2+t, new_obj))

        # # Extrapolate before beginning of objects:
        # if len(new_timestep_locations) > 1:
        #     t1, obj1 = new_timestep_locations[0]
        #     t2, obj2 = new_timestep_locations[1]
        #     # logging.info("Extrapolate before {} {}".format(obj1['bounding_box'], obj2['bounding_box']))

        #     x1, y1, w, h = obj1['bounding_box']
        #     x2, y2, _, _ = obj2['bounding_box']
        #     sprite = obj1['segmented_image'][y1:y1+h, x1:x1+w]
        #     img_h, img_w = obj1['segmented_image'].shape

        #     x1, y1, w, h, x2, y2 = float(x1), float(y1), float(w), float(h), float(x2), float(y2)

        #     for t in range(1, max_diff):
        #         # NOTE: may be extrapolated beyond the ends of the screen
        #         interpolated_bbox = [x1 - ((x2 - x1) * t / (t2 - t1)), y1 - ((y2 - y1) * t / (t2 - t1)), w, h]
        #         interpolated_bbox = tuple(map(lambda val: int(round(val)), interpolated_bbox))

        #         interpolated_centroid = np.array([interpolated_bbox[0] + (interpolated_bbox[2]/2),  interpolated_bbox[1] + (interpolated_bbox[3]/2)])

        #         # WARNING: copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
        #         # object sizes vary in the timesteps we're interpolating)
        #         new_obj = copy.deepcopy(obj1)
        #         new_obj['centroid'] = interpolated_centroid
        #         # logging.info("Extrapolate before id: {} i: {} bbox: {}".format(id, i, interpolated_bbox))
        #         segmented_image, new_interpolated_bbox = get_segmented_image(interpolated_bbox, sprite, img_w, img_h)
        #         if new_interpolated_bbox == None:
        #             continue
        #         new_obj['segmented_image'] = segmented_image
        #         new_obj['bounding_box'] = new_interpolated_bbox

        #         new_timestep_locations = [(t1-t, new_obj)] + new_timestep_locations

        # WITH EXTRAPOLATION AT THE MOMENT
        object_to_interpolated_timesteps[id] = new_timestep_locations

    # create interpolated trajectory
    new_trajectory = [{} for i in range(len(trajectory))]
    # object_to_interpolated_timesteps: {id: [(timestep, obj), (timestep, obj)...]}
    for id, timestep_locations in object_to_interpolated_timesteps.items():
        for timestep, obj in timestep_locations:
            # make sure the timestep is within the valid bounds (extrapolation goes beyond the known timesteps)
            if timestep >= 0 and timestep < len(trajectory):
                if 'objects' not in new_trajectory[timestep]:
                    new_trajectory[timestep]['objects'] = {}
                new_trajectory[timestep]['objects'][id] = obj

    for i,timestep in enumerate(new_trajectory):
        timestep['width'], timestep['height'] = trajectory[i]['width'], trajectory[i]['height']
    return new_trajectory


def encode_trajectory(trajectory, object_to_class, state_action_history):
    imagestr_to_number = {}
    number_to_image = {}
    encoded_trajectory = []
    i = 0

    ## grab EOS objects and add them to the trajectory.
    ## assumption that first-state EOS objects are exactly the same as later-on ones.
    first_state = state_action_history[0][0]
    eos_objects = {}
    for key in [k for k in first_state['instances'].keys() if k<-1000]:
        obj = first_state['instances'][key]
        eos_objects[key] = {
            'id': key,
            'bounding_box': obj['bounding_box'],
            'class_name': key,
            'shape_mask_num': "EOS objects don't have a shape_mask_num" #mask_id
        }

    for timestep in range(len(trajectory)):
        state = trajectory[timestep]['objects']
        encoded_timestep = {}
        for id, obj in state.items():
            x, y, w, h = obj['bounding_box']

            shape_mask = obj['segmented_image'][y:y+h, x:x+w]

            str_shape_mask = shape_mask.tostring()

            if str_shape_mask in imagestr_to_number:
                mask_id = imagestr_to_number[str_shape_mask]
            else:
                mask_id = i
                imagestr_to_number[str_shape_mask] = i
                number_to_image[i] = shape_mask
                i += 1


            encoded_timestep[id] = {
                'id': id,
                'bounding_box': obj['bounding_box'],
                'class_name': object_to_class[id],
                'shape_mask_num': mask_id
            }
        for id, eos_object in eos_objects.items():
            encoded_timestep[id] = eos_object
        encoded_trajectory.append(encoded_timestep)

    return (encoded_trajectory, number_to_image)

def add_EOS_objects(single_timestep_state, game_h, game_w):
    """Add EOS object to timestep.
    """
    screen_bounding_box = ((0, game_h), (game_w, 0))
    screen_low_x, screen_high_y = (screen_bounding_box[0])
    screen_high_x, screen_low_y = screen_bounding_box[1]
    screen_w = screen_high_x - screen_low_x
    screen_h = screen_high_y - screen_low_y

    new_color = (0.0, 0.0, 0.0)

    # top EOS object
    single_timestep_state[-1001] = {
        'id' : -1001,
        'class_name': "-1",
        'bounding_rect' : ((screen_low_x, screen_high_y+10), (screen_high_x, screen_high_y)),
        'bounding_box': (screen_low_x, screen_high_y+10, screen_w, 10),
        'position': ((screen_low_x + screen_high_x)/2, screen_high_y+5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        'color': new_color,
    }

    # bottom EOS object
    single_timestep_state[-1002] = {
        'id' : -1002,
        'class_name': "-1",
        'bounding_rect': ((screen_low_x, screen_low_y), (screen_high_x, screen_low_y-10)),
        'bounding_box': (screen_low_x, screen_low_y, screen_w, 10),
        'position': ((screen_low_x + screen_high_x)/2, screen_low_y-5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        'color': new_color,
    }

    # left EOS object
    single_timestep_state[-1003] = {
        'id': -1003,
        'class_name': "-2",
        'bounding_rect': ((screen_low_x-10, screen_high_y), (screen_low_x, screen_low_y)),
        'bounding_box': (screen_low_x-10, screen_high_y, 10, screen_h),
        'position': (screen_low_x-5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        'color': new_color,
    }

    # right EOS object
    single_timestep_state[-1004] = {
        'id': -1004,
        'class_name': "-2",
        'bounding_rect': ((screen_high_x, screen_high_y), (screen_high_x+10, screen_low_y)),
        'bounding_box': (screen_high_x, screen_high_y, 10, screen_h),
        'position': (screen_high_x+5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        'color': new_color,
    }

    return

def trajectory_to_sah(trajectory, new_trajectory, label_to_hue):
    """Convert interpolated trajectory to list of state-action tuples.

    Args:
        trajectory (list): interpolated trajectory
        new_trajectory (list): trackers trajectory
        label_to_hue (dict): color map for instances.

    Returns:
        list: list of (state, action) tuples.

    -----
    TODO: add comments to function. This is worth when transforming the function to online.
    """
    sah = []
    # action = None
    for timestep in range(len(trajectory)):
        state = trajectory[timestep]['objects']
        game_w, game_h  = trajectory[timestep]['width'], trajectory[timestep]['height']

        new_state = {}

        screen_bbox = ((0, game_h), (game_w, 0))
        props = {'size': (game_w, game_h),
                 'screen_bounding_box': screen_bbox}

        for id, obj in state.items():
            if id in [0]:
                continue

            x, y, w, h = obj['bounding_box']

            top_left_x = x
            top_left_y = game_h - y

            bottom_right_x = x + w
            bottom_right_y = (game_h - y) - h

            new_bbox = ((top_left_x, top_left_y), (bottom_right_x, bottom_right_y))

            c_x, c_y = obj['centroid']

            new_position = (c_x, game_h - c_y)

            new_color = hsv2rgb(label_to_hue[int(obj["class_id"])],1, 1)

            new_shape_mask = obj['segmented_image'][y:y+h, x:x+w]

            existence_flag = None
            if 'existence_flag' in obj:
                existence_flag = obj['existence_flag']

            # NOTE: new attributes must be inmutable otherwise effect detector will break.
            new_obj = {
                'id': id,
                'class_name': obj["class_id"],
                'bounding_rect': new_bbox,
                'position': new_position,
                'color': new_color,
                # NOTE(JP): WARNING - Be careful with passing orientation value
                # from perception. Motion breakes because movement is grounded on an
                # object's orentation.
                'orientation': 0.0,
                'shape_mask': new_shape_mask,
                'bounding_rect_dimensions': (w, h),
                'existence_flag': existence_flag,
                "walking_direction": obj["walking_direction"],
                "direction": obj["walking_direction"],
                "cooldown_timer":  obj["steps_since_last_moved"],
                "acceleration": tuple(obj["acceleration"])
            }

            assert new_shape_mask.shape == (top_left_y - bottom_right_y, bottom_right_x - top_left_x)

            new_state[id] = new_obj

        add_EOS_objects(new_state, game_h, game_w)

        # An ordered dict is used to control the order in which objects are displayed
        # in VGDL game. The biggest object goes and the back and the smallest in the front.
        ordered_state = OrderedDict(sorted(new_state.items(), key=lambda x: x[1]["bounding_rect_dimensions"][0] * x[1]["bounding_rect_dimensions"][1], reverse=True))

        state = {'instances': ordered_state,
                'props': props,
                'lives': new_trajectory[timestep]['lives'],
                "timestep": timestep,
                # NOTE: Do we even have information about dead_sprites, running lost, won, etc... I don't think so.
                # "dead_sprites": [], # NOTE: is this something we need?
                }
        action =  new_trajectory[timestep]['action']
        sah.append((state, action))
    return sah

def rename_sah_keys(state_action_history):
    """Set correct names in states for VGDLObject properties.
    TODO: this can be removed if I use tuples in the creation attributes in the SAH.
    """
    MULTIPLIER = 100
    for step in range(len(state_action_history)):
        current_state = state_action_history[step][0]['instances']

        for item, value in current_state.items():
            # adjust velocity
            if "back_velocity" in value.keys():
                value["velocity"] = np.array(value["forward_velocity"]) * MULTIPLIER


"""
How to use
-----
    >>> python -m perception.conncomp.run_detectors --game_name Breakout --num_timesteps 50 --class_burn 25 --generic_burn 0
    Other optional flags:
        --cache=True  # use perception cache so that you don't have to run perception everytime.
        --class_ids='6','10'  # limit inference to a subset of classes
        --enforce_single_keyboard=True # controller search will choose only one keyboard controller
"""

def main(argv):
    seed = 0
    M = 1e2

    # parser = argparse.ArgumentParser(description="ID and track objects in images")
    # parser.add_argument('--game_name', type=str, default='SpaceInvaders', help='game name')
    # parser.add_argument('--num_timesteps', type=int, default=50, help='num timesteps')
    # # parser.add_argument('--new_trajectory', type=str2bool,
    #                     # default=False, help='new_trajectory')
    # args = parser.parse_args()
    # num_timesteps = args.num_timesteps
    # game_name = args.game_name

    num_timesteps = FLAGS.num_timesteps
    game_name = FLAGS.game_name
    class_burn = FLAGS.class_burn
    generic_burn = FLAGS.generic_burn
    custom_policy = FLAGS.custom_policy
    record_windows = FLAGS.record_windows

    new_trajectory = True

    cwd = os.getcwd()
    gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"

    base_path = "perception/tmp/{}/".format(game_name)
    outpath_classes = base_path + "classes"
    if not os.path.exists(outpath_classes):
        os.makedirs(outpath_classes)
    outpath_persistent_objects = base_path + "persistent_objects"
    if not os.path.exists(outpath_persistent_objects):
        os.makedirs(outpath_persistent_objects)
    outpath_interpolated_trajectory = base_path + "interpolated_trajectory"
    if not os.path.exists(outpath_interpolated_trajectory):
        os.makedirs(outpath_interpolated_trajectory)
    perception_dir = '{}/perception/tmp/{}/'.format(cwd, game_name)
    if not os.path.exists(perception_dir):
        os.makedirs(perception_dir)

    sah_dir = '{}/inference/sah/{}/'.format(cwd, game_name)
    if not os.path.exists(sah_dir):
        os.makedirs(sah_dir)

    # Cache perception
    cache_file = sah_dir+'{}_{}_{}.p'.format(game_name, num_timesteps, class_burn, generic_burn)
    class_descriptions_file = sah_dir+'class_desc_{}_{}_{}.p'.format(game_name, num_timesteps, class_burn, generic_burn)
    flag_run_perception = not (FLAGS.cache and os.path.isfile(cache_file))
    logging.info(flag_run_perception, FLAGS.cache, os.path.isfile(cache_file), cache_file)

    if flag_run_perception:

        # 1. collect trajectory -- images, actions, lives
        print "Collecting new trajectory"
        env = gym.make("{}Deterministic-v0".format(game_name))
        imgs, actions, lives, rewards = collect_video(env, num_timesteps=num_timesteps, policy=custom_policy, seed=seed)

        # 2.1 init tracker
        tracker = Tracker(game_name=game_name)

        assert_msg = " Need more timesteps than burn in frames. At least {} timesteps required.".format(tracker.class_burn)
        assert FLAGS.num_timesteps > tracker.class_burn, assert_msg

        # 3. run perception
        print "\nStart perception..."
        tracker.run_perception(imgs, lives, actions)

        trajectory = tracker.trajectory

        # 4. convert trajectories
        new_trajectory = tracker.new_trajectory

        # 5. create sprite counters
        color_sprite_counter, grayscale_sprite_counter, hashes_to_sprites = tracker.create_sprite_counter(
            new_trajectory
        )

        # color_sprite_counter, grayscale_sprite_counter, hashes_to_sprites = create_sprite_counter(new_trajectory)

        object_to_class, class_to_object, all_views = construct_classes(new_trajectory, color_sprite_counter)

        objects_to_omit = choose_objects_to_omit()

        class_descriptions = tracker.class_manager.get_class_descriptions()

        interpolated_trajectory = trajectory_interpolation_and_extrapolation(trajectory)

        label_to_hue = create_hue_dictionary()

        save_images_with_class(trajectory, object_to_class, label_to_hue, game_name, outpath_classes, class_labels=True)

        save_images_with_class(trajectory, object_to_class, label_to_hue,
                            game_name, outpath_persistent_objects, objects_to_omit=objects_to_omit, class_labels=False)

        save_images_with_class(interpolated_trajectory, object_to_class, label_to_hue, game_name, outpath_interpolated_trajectory, class_labels=False)

        sah = trajectory_to_sah(interpolated_trajectory, new_trajectory, label_to_hue)

        compressed_trajectory = encode_trajectory(interpolated_trajectory, object_to_class, sah)

        with open(perception_dir+'trajectory.p', 'wb') as f:
            pickle.dump(compressed_trajectory, f)

        with open(perception_dir+'hashes_to_sprites.p', 'wb') as f:
            pickle.dump(hashes_to_sprites, f)

        with open(perception_dir+'all_views.p', 'wb') as f:
            pickle.dump(all_views, f)

        with open(class_descriptions_file, 'wb') as f:
            pickle.dump(class_descriptions, f)

        with open(cache_file, 'wb') as f:
            pickle.dump(sah, f)
    else:
        # Load state action history.
        with open(cache_file, "rb") as f:
            sah = pickle.load(f)
        # Load class_descriptions.
        with open(class_descriptions_file, "rb") as f:
            class_descriptions = pickle.load(f)
        objects_to_omit = choose_objects_to_omit()

    logging.info("RUNNING NEW INFERENCE")

    MODEL_LEARNER_PARAMS = {
        'timesteps_explained_by_combination_of_rules_threshold' : .8,
        'set_overlap_cutoff': .7,
        'condition_false_negative_rates': 0.,
        'condition_false_positive_rates': 0.,
        'effect_false_negative_rates': 0.,
        'effect_false_positive_rates': 0.0
    }
    PROPERTY_DETECTOR_PARAMS = {
    "recalculate_steps": 200,
    "consider_steps": 100,
    "use_mean_cooldown": True,
    }
    INFERENCE_ENGINE_BOOSTRAP_STEPS = num_timesteps - class_burn - generic_burn - 2

    # NOTE(JP): run inference on every step.
    inference_engine = InferenceEngine(
        game=FLAGS.game_name,
        classes_to_include_in_controller_search=FLAGS.class_ids,
        model_learner_parameters=MODEL_LEARNER_PARAMS,
        property_detector_parameters=PROPERTY_DETECTOR_PARAMS,
        bootstrap_steps=INFERENCE_ENGINE_BOOSTRAP_STEPS,
    )

    # Ingest every step sequentially to simulate agent execution flow
    for state, action in tqdm(sah):
        inference_engine.ingest(state, action, class_descriptions)


    m = inference_engine.model_learner

    # logging.info("RUNNING OLD INFERENCE")
    # parameters = {
    #     'timesteps_explained_by_combination_of_rules_threshold' : .8,
    #     'set_overlap_cutoff': .7,
    #     'condition_false_negative_rates': 0.,
    #     'condition_false_positive_rates': 0.,
    #     'effect_false_negative_rates': 0.,
    #     'effect_false_positive_rates': 0.0
    # }
    # # NOTE(JP): run inference on SAH at the end of it.
    # score, m = run_inference(
    #     parameters=parameters,
    #     state_action_history=sah,
    #     objects_to_omit=objects_to_omit,
    #     class_descriptions=class_descriptions,
    #     class_ids=FLAGS.class_ids,
    #     mean_cooldown=FLAGS.mean_cooldown
    # )

    # logging.info("FINISHED RUNNING OLD INFERENCE")

    # vgdl2 = m.convert_to_vgdl2(base_theory) ## should actually be in run_inference
    ## check that it's adding the EOS objects (indexed with negative class names) appropriately
    # logging.info("CONVERSION COMPLETE")

    # Set adequate names for VGDL Object properties
    rename_sah_keys(sah)

    with open(sah_dir+'sah.p', 'wb') as f:
        pickle.dump(sah, f)

    learned_model_dir = '{}/inference/learned_models/'.format(cwd)
    if not os.path.exists(learned_model_dir):
        os.makedirs(learned_model_dir)

    with open(learned_model_dir+'{}.p'.format(game_name), 'wb') as f:
        pickle.dump(m.best_pd_theory.game_desc, f)

    simple_model_object = Rules_Theory()

    simple_model_object.timestep_to_conditions = m.timestep_to_conditions
    simple_model_object.timestep_to_effects = m.timestep_to_effects
    simple_model_object.learned_rules = list(m.learned_rules)

    with open(perception_dir+'th.p', 'wb') as f:
        pickle.dump(simple_model_object, f)


# ## Run agent on first state of sah
# agent = EMPA()
# first_state = sah[0][0]
# agent._get_next_action(first_state)
if __name__ == "__main__":
    # logging.set_verbosity(logging.INFO)
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
