from random import randint
import numpy as np
from copy import deepcopy
import json
from time import time
import math
from rules_theory import Condition_Repr
from util import *
from IPython import embed
from absl import logging, flags
from scipy import ndimage

FLAGS = flags.FLAGS

TIMESTEP_LENGTH = 1.
EFFECT_MISMATCH_WEIGHT = 1.
ERROR_EPSILON = 1.5

# NOTE(JP): This configurations is suggested (by JP) for carnival.
# DISCRETIZATION = 5
# TIMESTEP_DISCRETIZED = TIMESTEP_LENGTH / DISCRETIZATION

# NOTE(JP): This configurations is suggested (by Ajay) for Breakout and Pong.
DISCRETIZATION = 4 #10
MAX_DISPLACEMENT = 8
STEPS_PER_TIMESTEP_LENGTH = 5
TIMESTEP_DISCRETIZED = TIMESTEP_LENGTH / STEPS_PER_TIMESTEP_LENGTH

# TODO(JP): Move to hyperparameters
PHYSICS_COLLISION_OVERLAP_THRESHOLD = 0.6
# HACK(GENERAL: hard coding - Should be redefined if screen size changes?)
ADJACENT_THRESHOLD = 50

def build_EOS_objects(screen_bounding_box):
    screen_low_x, screen_high_y = screen_bounding_box[0]
    screen_high_x, screen_low_y = screen_bounding_box[1]
    screen_w = screen_high_x - screen_low_x
    screen_h = screen_high_y - screen_low_y

    EOS_objects = {
        'EOS_right': {
                    'bounding_rect': ((screen_high_x, screen_high_y), (screen_high_x+10, screen_low_y)),
                    'shape_mask': np.ones((screen_h, 10)),
                    },
        'EOS_left': {
                    'bounding_rect': ((screen_low_x-10, screen_high_y), (screen_low_x, screen_low_y)),
                    'shape_mask': np.ones((screen_h, 10)),
                    },
        'EOS_bottom': {
                    'bounding_rect': ((screen_low_x, screen_low_y), (screen_high_x, screen_low_y-10)),
                    'shape_mask': np.ones((10, screen_w)),
                    },
        'EOS_top': {
                    'bounding_rect': ((screen_low_x, screen_high_y+10), (screen_high_x, screen_high_y)),
                    'shape_mask': np.ones((10, screen_w)),
                    },
    }

    return EOS_objects


def analyze_state_action_history_conditions(state_action_history, object_classes, sprite_cache, detected_values):
    '''
    Given a state action history, returns identified conditions, as a dictionary of (timestep -> conditions)
    mappings. Does NOT return velocity adjustment list. To add a new condition detector,
    build the detector function with input (instances) and append function to hierarchy_dict.
    '''
    num_timesteps = len(state_action_history)
    timesteps = [s["timestep"] for s, _ in state_action_history]
    first_timestep = min(timesteps)
    last_timestep = max(timesteps)
    if not detected_values:
        WINDOW_SIZE = len(state_action_history)
    else:
        WINDOW_SIZE = 15

    # timestep -> detected values
    #detected_values = {}

    for state, action in state_action_history[-WINDOW_SIZE:]:
        timestep = state["timestep"]
        idx = timestep - first_timestep
        props = state['props']


        current_state = state['instances']
        # NOTE(Sergio): #291 Adding interpolated states to condition detection
        #filtered_current_state = filter_state(current_state)

        detected_conditions = []

        # Disappearance collision check
        # ---
        # We rewind to collision detections for state some time in the past and
        # remove 'physics collisions' for which both objects involved are no longer present.
        # This is to account for cases where both objects die on touch.
        # Examples: Bullet-agent, bullet-alien interactions

        # number of timesteps to rewind to check object existence
        DISAPPEARANCE_REWIND = 5

        if idx > DISAPPEARANCE_REWIND - 1:
            # get collisions and ids of objects in current state
            prev_conditions = detected_values[timestep-DISAPPEARANCE_REWIND]
            prev_state = state_action_history[idx-DISAPPEARANCE_REWIND][0]['instances']

            current_ids = current_state.keys()

            filter_idx = []
            for i, pc in enumerate(prev_conditions):
                # filter out collision if both objects are now dead
                if pc.name == 'PhysicsCollision':
                    id_1 = pc.params[0].id
                    id_2 = pc.params[1].id
                    if id_1 not in current_ids and id_2 not in current_ids:
                        # logging.debug('DISAPPEARANCE EXISTENCE-REJECTED COLLISION: {}, {}'.format(id_1, id_2))
                        continue
                    elif id_1 in current_ids and id_2 in current_ids:
                        v1_same = current_state[id_1]['forward_velocity'] == prev_state[id_1]['forward_velocity']
                        v2_same = current_state[id_2]['forward_velocity'] == prev_state[id_2]['forward_velocity']
                        if v1_same and v2_same:
                            # logging.debug('DISAPPEARANCE VELOCITY-REJECTED COLLISION: {}, {}'.format(id_1, id_2))
                            continue
                    elif id_1 not in current_ids:
                        v2_same = current_state[id_2]['forward_velocity'] == prev_state[id_2]['forward_velocity']
                        if v2_same:
                            # logging.debug('DISAPPEARANCE VELOCITY-REJECTED COLLISION: {}, {}'.format(id_1, id_2))
                            continue
                    elif id_2 not in current_ids:
                        v1_same = current_state[id_1]['forward_velocity'] == prev_state[id_2]['forward_velocity']
                        if v1_same:
                            # logging.debug('DISAPPEARANCE VELOCITY-REJECTED COLLISION: {}, {}'.format(id_1, id_2))
                            continue

                filter_idx.append(i)

            detected_values[timestep-DISAPPEARANCE_REWIND] = [prev_conditions[i] for i in filter_idx]
            del filter_idx

        # loop through and apply condition detectors
        for detector in hierarchy_dict.keys():
            if detector == 'Collision':
                detected_conditions += hierarchy_dict[detector](current_state, object_classes, sprite_cache = sprite_cache)
            elif use_filtered_conditions[detector]:
                detected_conditions += hierarchy_dict[detector](current_state)
            else:
                detected_conditions += hierarchy_dict[detector](current_state)

        detected_values[timestep] = detected_conditions

    return detected_values


'''
The following functions identify conditions and their parameters.
Each function is of the following form:

(object instances) -> (list of identified conditions)
'''


# TODO: NEED TO RETURN BACK ALL POSSIBLE EFFECTS, WITH PARAMS, NOT JUST A SINGLE
def adjacent(instances, props):
    '''
    Conducts a pairwise check to check adjacency of objects. Note that the threshold value, ADJACENT_THRESHOLD,
    is defined above.
    '''
    conditions_list = []
    # doubly nested for loops for pairwise check
    for object_1 in instances:
        for object_2 in instances:
            object_1_x, object_1_y = instances[object_1]['position']
            object_1_x_vel, object_1_y_vel = instances[object_1]['forward_velocity']
            object_2_x, object_2_y = instances[object_2]['position']
            object_2_x_vel, object_2_y_vel = instances[object_2]['forward_velocity']

            # project out the locations of the two objects, and then assess adjacency
            object_1_proj = (object_1_x + object_1_x_vel * TIMESTEP_LENGTH,
                             object_1_y + object_1_y_vel * TIMESTEP_LENGTH)
            object_2_proj = (object_2_x + object_2_x_vel * TIMESTEP_LENGTH,
                             object_2_y + object_2_y_vel * TIMESTEP_LENGTH)
            if object_1 < object_2 and \
                    instances[object_1]['color'] != instances[object_2]['color'] and \
                    distance(object_1_proj, object_2_proj) <= ADJACENT_THRESHOLD:
                conditions_list.append(Condition_Repr('Adjacent', sorted(
                    [ObjectClass(object_1), ObjectClass(object_2)])))
    return conditions_list


def round_int_tuple(tup):
    def transform_val(val):
        if val < 0 and val % 1 == 0.5:
            return int(val)
        else:
            return int(round(val))

    return (transform_val(tup[0]), transform_val(tup[1]))


# def check_individual_collision(object_1, object_2, obj1, obj2):
#     '''
#     Helper function for collision detector: Given two objects with 'bounding_rect' and 'shape_name'
#     values, checks if they collide. Checks only given the objects' current locations. Uses bitmaps
#     for collision checks.
#     physics_collision param additionally checks if overlap between object masks is less then a
#     threshold for a collision. This is to avoid false positives in perception/in object positions.
#     '''

#     # get top left and bottom right coordinates along with shape masks
#     o1_tl = round_int_tuple(object_1['bounding_rect'][0])
#     o1_br = round_int_tuple(object_1['bounding_rect'][1])
#     o2_tl = round_int_tuple(object_2['bounding_rect'][0])
#     o2_br = round_int_tuple(object_2['bounding_rect'][1])
#     o1_shape_mask = object_1['shape_mask']
#     o2_shape_mask = object_2['shape_mask']

#     # If one rectangle is on left side of other
#     if(o1_tl[0] > o2_br[0] or o2_tl[0] > o1_br[0]):
#         return False, False

#     # If one rectangle is above other
#     if(o1_tl[1] < o2_br[1] or o2_tl[1] < o1_br[1]):
#         return False, False

#     # Else, the bounding boxes do intersect! Now we need to find if masks intersect.

#     # find bounding coordinates of the intersection of the object bounding boxes
#     int_x_min, int_x_max = min(o1_tl[0], o2_tl[0]), max(o1_br[0], o2_br[0])
#     int_y_min, int_y_max = min(o1_br[1], o2_br[1]), max(o1_tl[1], o2_tl[1])

#     int_size_x = int_x_max - int_x_min
#     int_size_y = int_y_max - int_y_min

#     if int_size_x == 0 or int_size_y == 0:
#         # means their boundaries touch but no overlap
#         return False, False

#     # create array to hold important part of shape masks
#     masks = np.zeros((int_size_y, int_size_x))

#     # get fragments of shape masks within the intersection
#     # NOTE(JP): The problem is that whenever we calculate fragments it can go wrong
#     # if our index is higher than the max index of the shape mask.
#     o1_mask_frag = np.copy(o1_shape_mask[
#         o1_tl[1] - min(int_y_max, o1_tl[1]): o1_tl[1] - max(o1_br[1], int_y_min),
#         max(int_x_min, o1_tl[0]) - o1_tl[0]: min(int_x_max, o1_br[0]) - o1_tl[0]
#     ])
#     output_shape = masks[
#         max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
#         max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
#     ].shape

#     o1_mask_frag.resize(output_shape)

#     o2_mask_frag = np.copy(o2_shape_mask[
#         o2_tl[1] - min(int_y_max, o2_tl[1]): o2_tl[1] - max(o2_br[1], int_y_min),
#         max(int_x_min, o2_tl[0]) - o2_tl[0]: min(int_x_max, o2_br[0]) - o2_tl[0]
#     ])
#     output_shape = masks[
#         max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
#         max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
#     ].shape
#     o2_mask_frag.resize(output_shape)

#     try:
#         masks[
#             max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
#             max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
#         ] += o1_mask_frag

#         masks[
#             max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
#             max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
#         ] += o2_mask_frag

#     except ValueError:
#         logging.info("O1: ({}, {}); O2: ({}, {}); Mins: ({}, {}), Maxs: ({}, {}), Sizes: ({}, {})".format(
#             o1_tl, o1_br, o2_tl, o2_br, int_x_min, int_y_min, int_x_max, int_y_max, int_size_x, int_size_y))
#         exit()

#     # find overlap
#     overlap = masks > np.max(o1_shape_mask)

#     # check collision
#     collided = np.any(overlap)

#     # check physics collision
#     overlap_area = float(np.count_nonzero(overlap))

#     # if the overlap area is zero that means the objects didn't collide
#     if overlap_area == 0:
#         return False, False

#     o1_mask_area = float(np.count_nonzero(o1_shape_mask))
#     o2_mask_area = float(np.count_nonzero(o2_shape_mask))
#     overlap_fraction = overlap_area / min([o1_mask_area, o2_mask_area])
#     physics_collided = (overlap_fraction < PHYSICS_COLLISION_OVERLAP_THRESHOLD) and collided

#     # if we just need to check if they touched
#     return collided, physics_collided


def get_overlap_area(o1_tl, o1_br, o1_shape_mask, o2_tl, o2_br, o2_shape_mask):
    # If one rectangle is on left side of other
    if(o1_tl[0] > o2_br[0] or o2_tl[0] > o1_br[0]):
        return False, False

    # If one rectangle is above other
    if(o1_tl[1] < o2_br[1] or o2_tl[1] < o1_br[1]):
        return False, False

    # Else, the bounding boxes do intersect! Now we need to find if masks intersect.

    # find bounding coordinates of the intersection of the object bounding boxes
    int_x_min, int_x_max = min(o1_tl[0], o2_tl[0]), max(o1_br[0], o2_br[0])
    int_y_min, int_y_max = min(o1_br[1], o2_br[1]), max(o1_tl[1], o2_tl[1])

    int_size_x = int_x_max - int_x_min
    int_size_y = int_y_max - int_y_min

    if int_size_x == 0 or int_size_y == 0:
        # means their boundaries touch but no overlap
        return False, False

    # create array to hold important part of shape masks
    masks = np.zeros((int_size_y, int_size_x))

    # get fragments of shape masks within the intersection
    # NOTE(JP): The problem is that whenever we calculate fragments it can go wrong
    # if our index is higher than the max index of the shape mask.
    o1_mask_frag = np.copy(o1_shape_mask[
        o1_tl[1] - min(int_y_max, o1_tl[1]): o1_tl[1] - max(o1_br[1], int_y_min),
        max(int_x_min, o1_tl[0]) - o1_tl[0]: min(int_x_max, o1_br[0]) - o1_tl[0]
    ])
    output_shape = masks[
        max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
        max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
    ].shape

    o1_mask_frag.resize(output_shape)

    o2_mask_frag = np.copy(o2_shape_mask[
        o2_tl[1] - min(int_y_max, o2_tl[1]): o2_tl[1] - max(o2_br[1], int_y_min),
        max(int_x_min, o2_tl[0]) - o2_tl[0]: min(int_x_max, o2_br[0]) - o2_tl[0]
    ])
    output_shape = masks[
        max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
        max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
    ].shape
    o2_mask_frag.resize(output_shape)

    try:
        masks[
            max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
            max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
        ] += o1_mask_frag

        masks[
            max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
            max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
        ] += o2_mask_frag

    except ValueError:
        logging.info("O1: ({}, {}); O2: ({}, {}); Mins: ({}, {}), Maxs: ({}, {}), Sizes: ({}, {})".format(
            o1_tl, o1_br, o2_tl, o2_br, int_x_min, int_y_min, int_x_max, int_y_max, int_size_x, int_size_y))
        exit()

    # find overlap
    overlap = masks > np.max(o1_shape_mask)

    # check collision
    collided = np.any(overlap)

    # check physics collision
    overlap_area = float(np.count_nonzero(overlap))
    return overlap_area


def dilate_mask(mask):
    # import cv2
    pad_width = 1
    mask_pad = np.pad(array=mask, pad_width=pad_width, mode='constant')
    struct = ndimage.generate_binary_structure(2, 2)
    dilated_mask = ndimage.binary_dilation(mask_pad, structure=struct).astype(mask_pad.dtype)
    # kernel = np.ones((dilation_level, dilation_level), np.uint8)
    # dilated_mask = cv2.dilate(mask_pad, kernel, iterations=1)
    return dilated_mask


def dilate_bounding_rect(bb):
    left_corner_x, top_corner_y = round_int_tuple(bb[0])
    right_corner_x, bottom_corner_y = round_int_tuple(bb[1])
    dilated_bb = (
        (left_corner_x - 1, top_corner_y + 1),
        (right_corner_x + 1, bottom_corner_y - 1)
    )
    return dilated_bb


def check_individual_collision(object_1, object_2, obj1, obj2):
    '''
    A collision is when two objects are very close to each other. When the limits of
    the bounding boxes are close to each other, we can assume that they are colliding.
    We operationalize this as a 1px distance between the bounding boxes.
    '''
    # get top left and bottom right coordinates along with shape masks
    o1_tl = round_int_tuple(object_1['bounding_rect'][0])
    o1_br = round_int_tuple(object_1['bounding_rect'][1])
    o1_shape_mask = object_1['shape_mask']

    o2_tl = round_int_tuple(object_2['bounding_rect'][0])
    o2_br = round_int_tuple(object_2['bounding_rect'][1])
    o2_shape_mask = object_2['shape_mask']

    # Add slack
    # o1_tl = (o1_tl[0] - 1, o1_tl[1] + 1)
    # o1_br = (o1_br[0] + 1, o1_br[1] - 1)
    # o2_tl = (o2_tl[0] - 1, o2_tl[1] + 1)
    # o2_br = (o2_br[0] + 1, o2_br[1] - 1)
    # o2_shape_mask = dilate_mask(o2_shape_mask)
    # o1_shape_mask = dilate_mask(o1_shape_mask)

    # If one rectangle is on left side of other
    if(o1_tl[0] > o2_br[0] or o2_tl[0] > o1_br[0]):
        return False, False

    # If one rectangle is above other
    if(o1_tl[1] < o2_br[1] or o2_tl[1] < o1_br[1]):
        return False, False

    # Else, the bounding boxes do intersect! Now we need to find if masks intersect.

    # find bounding coordinates of the intersection of the object bounding boxes
    int_x_min, int_x_max = min(o1_tl[0], o2_tl[0]), max(o1_br[0], o2_br[0])
    int_y_min, int_y_max = min(o1_br[1], o2_br[1]), max(o1_tl[1], o2_tl[1])

    int_size_x = int_x_max - int_x_min
    int_size_y = int_y_max - int_y_min

    if int_size_x == 0 or int_size_y == 0:
        # means their boundaries touch but no overlap
        return False, False

    # create array to hold important part of shape masks
    masks = np.zeros((int_size_y, int_size_x))

    # get fragments of shape masks within the intersection
    # NOTE(JP): The problem is that whenever we calculate fragments it can go wrong
    # if our index is higher than the max index of the shape mask.
    o1_mask_frag = np.copy(o1_shape_mask[
        o1_tl[1] - min(int_y_max, o1_tl[1]): o1_tl[1] - max(o1_br[1], int_y_min),
        max(int_x_min, o1_tl[0]) - o1_tl[0]: min(int_x_max, o1_br[0]) - o1_tl[0]
    ])
    output_shape = masks[
        max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
        max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
    ].shape

    o1_mask_frag.resize(output_shape)

    o2_mask_frag = np.copy(o2_shape_mask[
        o2_tl[1] - min(int_y_max, o2_tl[1]): o2_tl[1] - max(o2_br[1], int_y_min),
        max(int_x_min, o2_tl[0]) - o2_tl[0]: min(int_x_max, o2_br[0]) - o2_tl[0]
    ])
    output_shape = masks[
        max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
        max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
    ].shape
    o2_mask_frag.resize(output_shape)

    try:
        masks[
            max(0, int_y_max - o1_tl[1]): min(int_size_y, int_y_max - o1_br[1]),
            max(0, o1_tl[0] - int_x_min): min(int_size_x, o1_br[0] - int_x_min)
        ] += o1_mask_frag

        masks[
            max(0, int_y_max - o2_tl[1]): min(int_size_y, int_y_max - o2_br[1]),
            max(0, o2_tl[0] - int_x_min): min(int_size_x, o2_br[0] - int_x_min)
        ] += o2_mask_frag

    except ValueError:
        logging.info("O1: ({}, {}); O2: ({}, {}); Mins: ({}, {}), Maxs: ({}, {}), Sizes: ({}, {})".format(
            o1_tl, o1_br, o2_tl, o2_br, int_x_min, int_y_min, int_x_max, int_y_max, int_size_x, int_size_y))
        exit()

    # find overlap
    overlap = masks > np.max(o1_shape_mask)

    # check collision
    collided = np.any(overlap)

    # check physics collision
    overlap_area = float(np.count_nonzero(overlap))

    # if the overlap area is zero that means the objects didn't collide
    if overlap_area == 0:
        return False, False

    o1_mask_area = float(np.count_nonzero(o1_shape_mask))
    o2_mask_area = float(np.count_nonzero(o2_shape_mask))
    overlap_fraction = overlap_area / min([o1_mask_area, o2_mask_area])
    physics_collided = (overlap_fraction < PHYSICS_COLLISION_OVERLAP_THRESHOLD) and collided

    # if original_overlap_area <= 0 and overlap_area > 0:
    #     logging.debug('[v1] COLLISION BETWEEN {} and {}'.format(
    #         (obj1['id'], obj1['class_name']),
    #         (obj2['id'], obj2['class_name'])
    #     ))

    # if we just need to check if they touched
    return collided, physics_collided


def physics_collision(instances, overlap_threshold=0.1, return_object=False, verbose=False, sprite_cache={}):
    '''
    DEPRECATED
    Physics Collision Detector: conducts pairwise collision check of collisions. Projects each object
    forward, splitting a single timestep into DISCRETIZATION number of steps, and conducts
    collision detection on each one.

    If return_object is true, collision returns tuples of objects instead of names (colors) of objects
    in Condition_Repr. This is for use in other methods.
    '''
    # embed()

    conditions_list = []
    instance_list = list(instances)

    # doubly nested for loop conducts pairwise check between objects
    for i in range(len(instance_list)):
        object_1 = instances[instance_list[i]]

        # added this because there was an issue of the object not having a 'back_velocity' attribute.
        # not sure why the object was missing a back_velocity attribute though.
        if 'back_velocity' not in object_1:
            continue
        for j in range(i + 1, len(instance_list)):
            object_2 = instances[instance_list[j]]

            if 'back_velocity' not in object_2:
                continue

            # if both objects are stationary (most cases), no need for additional checks
            if object_1['back_velocity'][0] == 0 and object_1['back_velocity'][1] == 0 and \
                    object_2['back_velocity'][0] == 0 and object_2['back_velocity'][1] == 0:
                continue

            collided = False

            # conduct check for each of DISCRETIZATION projected locations
            for k in range(DISCRETIZATION):
                # o1 and o2 are the two objects 'repackaged' for teh check collision helper function
                shape_mask = sprite_cache[object_1['sprite_hash']]
                o1 = {
                    # 'shape_name': object_1['shape_name'],
                    'shape_mask': shape_mask,
                    'position': (
                        object_1['position'][0] + k *
                        TIMESTEP_DISCRETIZED * object_1['back_velocity'][0],
                        object_1['position'][1] + k *
                        TIMESTEP_DISCRETIZED * object_1['back_velocity'][1]
                    ),
                    'bounding_rect': (
                        (
                            object_1['bounding_rect'][0][0] + k *
                            TIMESTEP_DISCRETIZED *
                            object_1['back_velocity'][0],
                            object_1['bounding_rect'][0][1] + k *
                            TIMESTEP_DISCRETIZED *
                            object_1['back_velocity'][1],
                        ),
                        (
                            object_1['bounding_rect'][1][0] + k *
                            TIMESTEP_DISCRETIZED *
                            object_1['back_velocity'][0],
                            object_1['bounding_rect'][1][1] + k *
                            TIMESTEP_DISCRETIZED *
                            object_1['back_velocity'][1],
                        )
                    ),
                }

                shape_mask = sprite_cache[object_2['sprite_hash']]
                o2 = {
                    'shape_mask': shape_mask,
                    'position': (
                        object_2['position'][0] + k *
                        TIMESTEP_DISCRETIZED * object_2['back_velocity'][0],
                        object_2['position'][1] + k *
                        TIMESTEP_DISCRETIZED * object_2['back_velocity'][1]
                    ),
                    'bounding_rect': (
                        (
                            object_2['bounding_rect'][0][0] + k *
                            TIMESTEP_DISCRETIZED *
                            object_2['back_velocity'][0],
                            object_2['bounding_rect'][0][1] + k *
                            TIMESTEP_DISCRETIZED *
                            object_2['back_velocity'][1],
                        ),
                        (
                            object_2['bounding_rect'][1][0] + k *
                            TIMESTEP_DISCRETIZED *
                            object_2['back_velocity'][0],
                            object_2['bounding_rect'][1][1] + k *
                            TIMESTEP_DISCRETIZED *
                            object_2['back_velocity'][1],
                        )
                    ),
                }

                # if collided, no need to continue checking discretized locations so we break
                if check_individual_collision(o1, o2, object_1, object_2, physics_collision=True, overlap_threshold=overlap_threshold):
                    collided = True
                    if verbose:
                        logging.debug('ACCEPTED BETWEEN {} and {}'.format(
                            (object_1['id'], object_1['class_name']),
                            (object_2['id'], object_2['class_name'])
                        ))
                    break
                else:
                    # if verbose:
                        # logging.debug('REJECTED BETWEEN {} and {}'.format(
                            # (object_1['id'], object_1['class_name']),
                            # (object_2['id'], object_2['class_name'])
                        # ))
                    pass

            # if collision, sort the object names (for hashing purposes), and add to collision list
            if collided:
                if return_object:
                    conditions_list.append(
                        (instance_list[i], instance_list[j]))
                else:
                    conditions_list.append(Condition_Repr('PhysicsCollision', sorted(
                        [ObjectClass(object_1), ObjectClass(object_2)])))

    return conditions_list

def collision(instances, object_classes, return_object=False, sprite_cache = {}):
    '''
    Collision Detector: conducts pairwise collision check of collisions. Projects each object
    forward, splitting a single timestep into DISCRETIZATION number of steps, and conducts
    collision detection on each one.

    If return_object is True, collision returns 2 lists, one with the names and another with tuples of objects instead of names (colors) of objects
    in Condition_Repr. This is for use in other methods.
    '''
    # embed()
    instances = deepcopy(instances)
    for _, obj in instances.items():
        shape_mask = sprite_cache[obj["sprite_hash"]]
        obj["shape_mask"] = dilate_mask(shape_mask)
        obj['bounding_rect'] = dilate_bounding_rect(obj['bounding_rect'])


    conditions_list = []
    instance_list = list(instances)
    player_class = object_classes["agent_class"] if "agent_class" in object_classes else None

    # doubly nested for loop conducts pairwise check between objects
    for i in range(len(instance_list)):
        object_1 = instances[instance_list[i]]

        # added this because there was an issue of the object not having a 'back_velocity' attribute.
        # not sure why the object was missing a back_velocity attribute though.
        if 'mean_velocity' not in object_1:
            continue

        for j in range(i + 1, len(instance_list)):
            object_2 = instances[instance_list[j]]

            if 'mean_velocity' not in object_2:
                continue

            # Ignore collision between ZOC and agent.
            # TODO(JP): is there a cleaner way to avoid detecting this collisions.
            # We can get the agent from object concept parser.

            if set([object_1["name"], object_2["name"]]) == set(["-2001", player_class]):
                continue

            # if both objects are stationary (most cases), no need for additional checks
            if object_1['mean_velocity'][0] == 0 and object_1['mean_velocity'][1] == 0 and \
                    object_2['mean_velocity'][0] == 0 and object_2['mean_velocity'][1] == 0:
                continue

            collided = False

            # HACK (Ajay): custom discretization and timestep discretized for Ball, EOS in breakout
            discretization = DISCRETIZATION
            timestep_discretized = TIMESTEP_DISCRETIZED
            # if 'ball_class' in object_classes:
            #     ball_class = object_classes['ball_class'][0]
            #     eos_class = '-1'
                # if FLAGS.game_name == 'Breakout' and set([object_1['class_name'], object_2['class_name']]) == set([ball_class, eos_class]):
                #     discretization = 17
                #     timestep_discretized = 1.0

            # conduct check for each of DISCRETIZATION projected locations
            for k in range(discretization):
                # o1 and o2 are the two objects 'repackaged' for teh check collision helper function
                shape_mask = sprite_cache[object_1['sprite_hash']]
                extrapolate_object_1 = int(object_1['enough_evidence_to_extrapolate_in_collision'])
                displacement_x = k * timestep_discretized * object_1['mean_velocity'][0] / 100.0
                displacement_y = k * timestep_discretized * object_1['mean_velocity'][1] / 100.0

                # We verify if this extrapolation is enormus, if it is we stop it from happening
                max_x_displacement = (DISCRETIZATION -1) * timestep_discretized * object_1['mean_velocity'][0] / 100.0
                max_y_displacement = (DISCRETIZATION -1) * timestep_discretized * object_1['mean_velocity'][1] / 100.0
                if abs(max_x_displacement) > MAX_DISPLACEMENT:
                    displacement_x = 0
                if abs(max_y_displacement) > MAX_DISPLACEMENT:
                    displacement_y = 0

                o1 = {
                    'shape_mask': shape_mask,
                    'position': (
                        object_1['position'][0] + displacement_x * extrapolate_object_1,
                        object_1['position'][1] + displacement_y * extrapolate_object_1,
                    ),
                    'bounding_rect': (
                        (
                            object_1['bounding_rect'][0][0] + displacement_x * extrapolate_object_1,
                            object_1['bounding_rect'][0][1] + displacement_y * extrapolate_object_1,
                        ),
                        (
                            object_1['bounding_rect'][1][0] + displacement_x * extrapolate_object_1,
                            object_1['bounding_rect'][1][1] + displacement_y * extrapolate_object_1,
                        )
                    )
                }
                shape_mask = sprite_cache[object_2['sprite_hash']]
                extrapolate_object_2 = int(object_2['enough_evidence_to_extrapolate_in_collision'])
                displacement_x = k * timestep_discretized * object_2['mean_velocity'][0] / 100.0
                displacement_y = k * timestep_discretized * object_2['mean_velocity'][1] / 100.0

                # We verify if this extrapolation is enormus, if it is we stop it from happening
                max_x_displacement = (DISCRETIZATION -1) * timestep_discretized * object_2['mean_velocity'][0] / 100.0
                max_y_displacement = (DISCRETIZATION -1) * timestep_discretized * object_2['mean_velocity'][1] / 100.0
                if abs(max_x_displacement) > MAX_DISPLACEMENT:
                    displacement_x = 0
                if abs(max_y_displacement) > MAX_DISPLACEMENT:
                    displacement_y = 0

                o2 = {
                    # 'shape_name': object_2['shape_name'],
                    'shape_mask': shape_mask,
                    'position': (
                        object_2['position'][0] + displacement_x * extrapolate_object_2,
                        object_2['position'][1] + displacement_y * extrapolate_object_2,
                    ),
                    'bounding_rect': (
                        (
                            object_2['bounding_rect'][0][0] + displacement_x * extrapolate_object_2,
                            object_2['bounding_rect'][0][1] + displacement_y * extrapolate_object_2,
                        ),
                        (
                            object_2['bounding_rect'][1][0] + displacement_x * extrapolate_object_2,
                            object_2['bounding_rect'][1][1] + displacement_y * extrapolate_object_2,
                        )
                    ),
                }

                # if collided, no need to continue checking discretized locations so we break
                collided, physics_collided = check_individual_collision(o1, o2, object_1, object_2)

                if collided and physics_collided:
                    break

            # if collision, sort the object names (for hashing purposes), and add to collision list
            if collided:
                if return_object:
                    conditions_list.append(
                        (instance_list[i], instance_list[j]))
                else:
                    conditions_list.append(Condition_Repr('Collision', sorted(
                        [ObjectClass(object_1), ObjectClass(object_2)])))
            if physics_collided:
                conditions_list.append(Condition_Repr('PhysicsCollision', sorted(
                    [ObjectClass(object_1), ObjectClass(object_2)])))

    return conditions_list

#NOTE(JP): Disabeled PhysicsCollision because it breaks when building the lexicon for the scene.
condition_clusters = {
    'Collision': 'Collision',
}
# condition_clusters = [('collision')]


hierarchy_dict = {
    # 'adjacent': adjacent,
    'Collision': collision,
}


use_filtered_conditions = {
    'Collision': True,
}
