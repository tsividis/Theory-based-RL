"""
deprecated_class_creation.py
-----

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict

# Third Party
from absl import app
from absl import flags
from absl import logging
import numpy as np

# Local
from perception.conncomp.utils import hsv2rgb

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