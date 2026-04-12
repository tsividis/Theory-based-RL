from absl import app
from absl import flags

import cv2
import numpy as np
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
from collections import defaultdict
import json
import copy

from perception.conncomp.tracker import Tracker
from perception.utils import collect_video, str2bool
from perception.conncomp.utils import mask_img, infer_background, open_gif, create_gif, display_image
from perception.conncomp.shape_tracking import run_perception, convert_trajectory, create_sprite_counter
from inference.detection_engine import conduct_inference, run_inference
from inference.detection_inference.rules_theory import Rules_Theory
from perception.conncomp.image_processing import (
    create_hue_dictionary,
    color_image,
)

flags.DEFINE_string("game_name", "SpaceInvaders", "Name of game executed.")
FLAGS = flags.FLAGS

def hash_image(image1):
    return str(image1)

## sprite_counter right now maintains how many times we've seen a particular sprite, independently of which object we've assigned it to.
## also sprite counter right now is calculated after-the-fact on all of the timesteps, so checking its contents at t=1 is cheating; you won't have that info when you actually make that decision at t=1.

def analyze_sprite_views(trajectory, sprite_counter):
    """returns:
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
    if len(num_appearances)==1:
        return num_appearances
    half_std = num_deviations * (np.std(num_appearances) / 2.)
    mean = np.mean(num_appearances)
    bottom = mean - half_std
    return [n for n in num_appearances if bottom<=n]

def return_allowable_views(trajectory, sprite_counter):
    """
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

def save_images_with_class(trajectory, object_to_class, label_to_hue, game_name, outpath, objects_to_omit=[]):
    new_imgs = []
    print "Saving a trajectory out to {}".format(outpath)
    for i in tqdm(range(len(trajectory))):
        new_imgs.append(
            color_image(
                trajectory[i],
                label_to_hue,
                save_name="{}/{}_{}.png".format(outpath, game_name, i),
                object_to_class=object_to_class, objects_to_omit=objects_to_omit,
            )
        )

    # create_gif(game_name, len(trajectory))

# HACK(GENERAL: Hard coding - Screen Size)
def get_segmented_image(bounding_box, cropped_image, img_w, img_h):
    # if bounding_box == (213, 129, 2, 2):
    #     embed()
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

def trajectory_interpolation(trajectory):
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
        for i in range(len(timestep_locations)-1):
            t1, obj1 = timestep_locations[i]
            t2, obj2 = timestep_locations[i+1]
            # HACK(GENERAL: Hard coding - Screen Size)
            new_timestep_locations.append((t1, obj1))
            x1, y1, w, h = obj1['bounding_box']
            x2, y2, _, _ = obj2['bounding_box']
            sprite = obj1['segmented_image'][y1:y1+h, x1:x1+w]
            img_h, img_w = obj1['segmented_image'].shape

            x1, y1, w, h, x2, y2 = float(x1), float(y1), float(w), float(h), float(x2), float(y2)

            max_diff = max(max_diff, t2 - t1)

            for t in range(1, t2-t1):
                interpolated_bbox = [x1 + ((x2 - x1) * t / (t2 - t1)), y1 + ((y2 - y1) * t / (t2 - t1)), w, h]
                interpolated_bbox = tuple(map(lambda val: int(round(val)), interpolated_bbox))

                interpolated_centroid = np.array([interpolated_bbox[0] + (interpolated_bbox[2]/2),  interpolated_bbox[1] + (interpolated_bbox[3]/2)])

                # WARNING: copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
                # object sizes vary in the timesteps we're interpolating)
                new_obj = copy.deepcopy(obj1)
                new_obj['centroid'] = interpolated_centroid
                # logging.info("id: {} i: {} bbox: {}".format(id, i, interpolated_bbox))
                # HACK(GENERAL: Hard coding - Screen Size)
                segmented_image, new_interpolated_bbox = get_segmented_image(interpolated_bbox, sprite, img_w, img_h)
                if new_interpolated_bbox == None:
                    continue
                new_obj['segmented_image'] = segmented_image
                new_obj['bounding_box'] = new_interpolated_bbox
                new_obj['existence_flag'] = 'interpolated'

                new_timestep_locations.append((t1+t, new_obj))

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

        # TODO


def encode_trajectory(trajectory, object_to_class):
    imagestr_to_number = {}
    number_to_image = {}
    encoded_trajectory = []
    i = 0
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
        encoded_trajectory.append(encoded_timestep)

    return (encoded_trajectory, number_to_image)

def add_EOS_objects(single_timestep_state, game_h, game_w):
    screen_bounding_box = ((0, game_h), (game_w, 0))
    screen_low_x, screen_high_y = (screen_bounding_box[0])
    screen_high_x, screen_low_y = screen_bounding_box[1]
    screen_w = screen_high_x - screen_low_x
    screen_h = screen_high_y - screen_low_y

    new_color = (0.0, 0.0, 0.0)

    # top EOS object
    single_timestep_state[-1] = {
        'id' : -1,
        'class_name': -1,
        'bounding_rect' : ((screen_low_x, screen_high_y+10), (screen_high_x, screen_high_y)),
        'position': ((screen_low_x + screen_high_x)/2, screen_high_y+5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        'color': new_color,
    }

    # bottom EOS object
    single_timestep_state[-2] = {
        'id' : -2,
        'class_name': -1,
        'bounding_rect': ((screen_low_x, screen_low_y), (screen_high_x, screen_low_y-10)),
        'position': ((screen_low_x + screen_high_x)/2, screen_low_y-5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        'color': new_color,
    }

    # left EOS object
    single_timestep_state[-3] = {
        'id': -3,
        'class_name': -1,
        'bounding_rect': ((screen_low_x-10, screen_high_y), (screen_low_x, screen_low_y)),
        'position': (screen_low_x-5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        'color': new_color,
    }

    # right EOS object
    single_timestep_state[-4] = {
        'id': -4,
        'class_name': -1,
        'bounding_rect': ((screen_high_x, screen_high_y), (screen_high_x+10, screen_low_y)),
        'position': (screen_high_x+5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        'color': new_color,
    }

    return

def trajectory_to_sah(trajectory, new_trajectory, object_to_class, actions):
    sah = []
    # action = None
    for timestep in range(len(trajectory)):
        state = trajectory[timestep]['objects']
        game_h, game_w = trajectory[timestep]['height'], trajectory[timestep]['width']

        new_state = {}

        screen_bbox = ((0, game_h), (game_w, 0))

        props = {'size': (game_h, game_w),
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
            new_color = (0.0, 0.0, 0.0) ## TODO: CLASS NAME, NOT COLOR-> (DETERMINE CLASS FN)
            new_shape_mask = obj['segmented_image'][y:y+h, x:x+w]

            existence_flag = None
            if 'existence_flag' in obj:
                existence_flag = obj['existence_flag']

            new_obj = {
                'id': id,
                'class_name': object_to_class[id],
                'bounding_rect': new_bbox,
                'position': new_position,
                'color': new_color,
                'orientation': 0.0,
                'shape_mask': new_shape_mask,
                'bounding_rect_dimensions': (w, h),
                'existence_flag': existence_flag,
            }

            assert new_shape_mask.shape == (top_left_y - bottom_right_y, bottom_right_x - top_left_x)

            new_state[id] = new_obj

        add_EOS_objects(new_state, game_h, game_w)

        state = {'instances': new_state,
                'props': props,
                'lives': new_trajectory[timestep]['lives']}
                # 'action': new_trajectory[timestep]['action']}
        action = actions[timestep]
        sah.append((state, action))
    return sah


def main(argv):
    seed = 0
    M = 1e2

    parser = argparse.ArgumentParser(description="ID and track objects in images")
    parser.add_argument('--game_name', type=str, default='SpaceInvaders', help='game name')
    parser.add_argument('--num_timesteps', type=int, default=50, help='num timesteps')
    # parser.add_argument('--new_trajectory', type=str2bool,
                        # default=False, help='new_trajectory')
    args = parser.parse_args()
    num_timesteps = args.num_timesteps
    game_name = args.game_name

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


    # 1. collect trajectory -- images, actions, lives
    print "Collecting new trajectory"
    env = gym.make("{}-v0".format(game_name))
    imgs, actions, lives, rewards = collect_video(env, num_timesteps=num_timesteps, seed=seed)

    # 2.1 init tracker
    tracker = Tracker(game_name=game_name)

    # 3. run perception
    print "\nStart perception..."
    tracker.run_perception(imgs)

    trajectory = tracker.trajectory


    # 4. convert trajectories
    new_trajectory = tracker.convert_trajectory(tracker.trajectory, imgs, lives, actions)

    interpolated_trajectory_cache = []
    trajectory_cache = []
    new_trajectory_cache = []
    sah_cache = []
    action_cache = []

    objects_to_omit = choose_objects_to_omit()
    label_to_hue = create_hue_dictionary()

    inference_parameters = {
        'timesteps_explained_by_combination_of_rules_threshold' : .8,
        'set_overlap_cutoff': .7,
        'condition_false_negative_rates': 0.,
        'condition_false_positive_rates': 0.,
        'effect_false_negative_rates': 0.,
        'effect_false_positive_rates': 0.0
    }


    for timestep in range(num_timesteps):
        current_trajectory = trajectory[timestep]
        current_new_trajectory = new_trajectory[timestep]
        current_action = actions[timestep]

        trajectory_cache.append(current_trajectory)
        new_trajectory_cache.append(current_new_trajectory)
        action_cache.append(current_action)

        # use a burn-in of 10 timesteps
        if timestep < 10:
            continue

        # update_sprite_counters requires array (can do multiple timestep processing)
        current_color_sprite_counter, current_grayscale_sprite_counter, current_hashes_to_sprites = tracker.update_sprite_counters(
            new_trajectory_cache[-1:]
        )

        # TODO: do we need online class construction?
        current_object_to_class, current_class_to_object, current_all_views = construct_classes(new_trajectory_cache, current_color_sprite_counter)

        # assumption: interpolation across more than 10 timesteps is rare and unnecessary
        current_interpolated_trajectory = trajectory_interpolation(trajectory_cache[timestep-10:])
        interpolated_trajectory_cache[timestep-10:] = current_interpolated_trajectory
        current_sah = trajectory_to_sah(current_interpolated_trajectory, new_trajectory_cache[timestep-10:], current_object_to_class, action_cache[timestep-10:])
        sah_cache[timestep-10:] = current_sah

        logging.info("RUNNING NEW INFERENCE TIMESTEP {}".format(timestep))
        score, m = run_inference(parameters=inference_parameters, state_action_history=sah_cache, objects_to_omit=objects_to_omit)
        logging.info("FINISHED RUNNING NEW INFERENCE TIMESTEP {}".format(timestep))
        embed()


if __name__ == "__main__":
    app.run(main)
