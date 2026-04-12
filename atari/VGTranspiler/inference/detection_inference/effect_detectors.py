"""
effect_detectors.py
-----
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from copy import deepcopy
import json
import math
from random import randint
from time import time

# Third party
from absl import logging
from absl import flags
from IPython import embed
import numpy as np

# Local
from inference.detection_inference.util import ObjectClass
from rules_theory import Effect_Repr
from perception.conncomp.image_processing import display
from util import *
from util import filter_state
from vgtranspiler.engine import constants as constants

FLAGS = flags.FLAGS

# tried using get_dt(), but flags are initialized after timestep_length is initialized
TIMESTEP_LENGTH = 1.
ERROR_EPSILON_PIXEL = 1.5
ERROR_EPSILON_ANGLE = 0.1
ERROR_EPSILON_NORMED_VELOCITIES = 0.01
ERROR_EPSILON_VELOCITIES = 0
BLUR_RADIUS = 0

def analyze_state_action_history_effects(state_action_history, delta_timesteps_to_classes, player_classes=[], detected_conditions=None, detected_values={}):
    '''
    Given a state action history, returns identified effects, as a dictionary of (timestep -> effects)
    mappings. Also returns velocity adjustment list (for teleport effects). To add a new effect detector,
    build the detector function with input (lost_instances, new_instances, changed_instances,
    unchanged_instances) and append function to hierarchy_dict and timestep adjustment dictionary
    '''
    if not detected_values:
        WINDOW_SIZE = len(state_action_history)
    else:
        WINDOW_SIZE = 15
    num_timesteps = len(state_action_history)
    timesteps = [s["timestep"] for s, _ in state_action_history]
    first_timestep = min(timesteps)
    last_timestep = max(timesteps)

    # mapping of timestep -> set of object IDs requiring adjustment (i.e. 4 -> {Obj 123})
    velocity_adjustment_list = {}
    # for spawn_on_class. Dictionary maps tuples (source color, spawn color) to set of positions of source/spawn
    source_spawn_to_position = {}
    # for spawn_at_location. Dictionary maps spawn color and orientation to list of positions of spawn
    spawn_to_position = {}

    # initialize detected values and velocity adjustment list datastructure
    for timestep in timesteps:
        velocity_adjustment_list[timestep] = set()

    # run detectors for each timestep
    for state, action in state_action_history[-WINDOW_SIZE:-1]:
        timestep = state["timestep"]
        idx = timestep - first_timestep

        previous_state = state_action_history[idx][0]['instances']
        current_state = state_action_history[idx + 1][0]['instances']
        # TODO(JP): Fix involves commenting this block.
        # future_state = None
        # kill_future_state = None

        # TODO(JP): Fix involves commenting this block.
        # if timestep <= last_timestep - 6:
        #     future_state = state_action_history[idx + 5][0]['instances']

        # TODO(JP): Fix involves commenting this block.
        # KILL_INTERVAL = 20
        # if timestep <= last_timestep - KILL_INTERVAL - 1:
        #     kill_future_state = state_action_history[idx + KILL_INTERVAL][0]['instances']

        # NOTE(Sergio): #291 Adding interpolated states to effect detector
        #filtered_previous_state = filter_state(previous_state)
        #filtered_current_state = filter_state(current_state)

        # TODO(JP): Fix involves commenting this block.
        # if future_state != None:
        #     filtered_future_state = filter_state(future_state)
        # if kill_future_state != None:
        #     filtered_kill_future_state = filter_state(kill_future_state)

        previous_lives = state_action_history[idx][0]['lives']
        current_lives = state_action_history[idx + 1][0]['lives']
        current_reward = state_action_history[idx + 1][0]['reward']
        current_done = state_action_history[idx + 1][0]['done']

        # grab changes to the state between successive timesteps (between t and t+1)
        lost_instances, new_instances, changed_instances, unchanged_instances = state_differences(previous_state, current_state)
        # logging.info("Loss instances on step : {}".format(timestep))
        # for obj_id, obj in lost_instances.iteritems():
        #     logging.info("Lost (id: {}, class: {})".format(obj_id, obj["class_name"]))

        # TODO(JP): Fix involves commenting this block.
        # if future_state != None:
        #     future_lost_instances, future_new_instances, future_changed_instances, future_unchanged_instances = state_differences(previous_state, future_state)
        # if kill_future_state != None:
        #     kill_future_lost_instances, kill_future_new_instances, kill_future_changed_instances, kill_future_unchanged_instances = state_differences(previous_state, kill_future_state)
        # else:
        #     kill_future_lost_instances, kill_future_new_instances, kill_future_changed_instances, kill_future_unchanged_instances = {}, {}, {}, {}

        # grab changes to the state between successive timesteps (between t and t+1)
        # filtered_lost_instances, filtered_new_instances, filtered_changed_instances, filtered_unchanged_instances = state_differences(filtered_previous_state, filtered_current_state)

        # apply each detector
        for detector in hierarchy_dict.keys():

            if detector == "Reward":
                detected_single_effect, velocity_single_adjustment = reward(current_reward)

            elif detector == "LoseGame":
                detected_single_effect, velocity_single_adjustment = lose_game(current_done)

            elif detector == "LossOfLife":
                detected_single_effect, velocity_single_adjustment = loss_of_life(previous_lives, current_lives)

            # elif detector == "IncreaseAmmo":
                # detected_single_effect, velocity_single_adjustment = loss_of_life(previous_lives, current_lives)

            # for spawn_on_class. spawn_on_class needs another parameter in order to keep track of spawning across all timesteps
            elif detector == 'SpawnOnClass':
                detected_single_effect, velocity_single_adjustment = spawn_on_class(lost_instances, new_instances, changed_instances, unchanged_instances, source_spawn_to_position)

            # spawn_at_location. spawn_at_location needs another parameter to keep track of spawning across all timesteps
            elif detector == 'SpawnAtLocation':
                detected_single_effect, velocity_single_adjustment = spawn_at_location(lost_instances, new_instances, changed_instances, unchanged_instances, spawn_to_position)

            elif detector == 'InelasticWallCollision':
                # TODO(JP): can we encapsulate this in a function.
                if detected_conditions != None:
                    timestep_collisions = [c for c in detected_conditions[timestep] if c.name == 'Collision']

                    if len(timestep_collisions) != 0:
                        # collision was detected, so there is a chance of IWC
                        future_idx = idx + 4
                        future_idx = future_idx if future_idx < num_timesteps - 1 else num_timesteps - 2
                        future_state = state_action_history[future_idx][0]['instances']

                        past_idx = idx - 4
                        past_idx = past_idx if past_idx > 0 else 0
                        past_state = state_action_history[past_idx][0]['instances']

                        # check for IWC effect
                        detected_single_effect, velocity_single_adjustment = inelastic_wall_collision(
                            previous_instances=previous_state,
                            future_instances=future_state,
                            past_instances=past_state,
                            collisions=timestep_collisions
                        )
                    else:
                        detected_single_effect, velocity_single_adjustment = [], []
                else:
                    detected_single_effect, velocity_single_adjustment = [], []

            elif detector == 'Kill':
                # if kill_future_state != None:
                #     detected_single_effect, velocity_single_adjustment = hierarchy_dict[detector](
                #         kill_future_lost_instances, kill_future_new_instances, kill_future_changed_instances, kill_future_unchanged_instances
                #     )
                # else:
                #     detected_single_effect, velocity_single_adjustment = [], []

            # TODO(JP): Go over this fix with ajay.
                detected_single_effect, velocity_single_adjustment = kill(
                    lost_instances,
                    new_instances,
                    changed_instances,
                    unchanged_instances,
                    distance_threshold=0
                )

            # TODO(JP): Go over this fix with ajay.
            elif detector == 'ExtrapolatedKill':
                detected_single_effect, velocity_single_adjustment, effect_list_with_timestep_adjustment = extrapolated_kill(
                    lost_instances,
                    new_instances,
                    changed_instances,
                    unchanged_instances,
                    distance_threshold=0
                )

            else:
                # if use_filtered_effects[detector]:
                #     detected_single_effect, velocity_single_adjustment = hierarchy_dict[detector](
                #         filtered_lost_instances, filtered_new_instances, filtered_changed_instances, filtered_unchanged_instances)
                # else:
                detected_single_effect, velocity_single_adjustment = hierarchy_dict[detector](
                    lost_instances, new_instances, changed_instances, unchanged_instances)

            adjusted_timestep = effect_timestep_adjustments[detector] + timestep

            # --------------------------------------------------------------------------------------------------
            # TODO(JP):
            # This section is a mess.
            # (1) There is a particular case for ExtrapolatedKill for handling adding new effects to detected values.
            # (2) There are two hardcoded functions `kill_lossoflife_hack` and `shape_unknown_effect_detector`.
            # We should refactor the version and streamline the logic.

            # HACK: Adjust timestep so that Kill appears 35 steps before in SI only for the agent.
            adjusted_timestep = kill_lossoflife_hack(
                detector,
                detected_single_effect,
                adjusted_timestep,
                lost_instances,
                player_classes
            )

            # TODO(JP): Fix involves commenting this block.
            # if adjusted_timestep < last_timestep and adjusted_timestep >= 0:
            #      if adjusted_timestep not in detected_values.keys():
            #          detected_values[adjusted_timestep] = []
            #      detected_values[adjusted_timestep] += detected_single_effect

            # # add to velocity adjustment list, if needed
            # if adjusted_timestep < last_timestep and adjusted_timestep >= 0:
            #     if adjusted_timestep not in velocity_adjustment_list.keys():
            #         velocity_adjustment_list[adjusted_timestep] = set()
            #     velocity_adjustment_list[adjusted_timestep].update(velocity_single_adjustment)

            # TODO(JP): Go over this fix with ajay.
            if detector == 'ExtrapolatedKill':
                for effect, timestep_adjustment in effect_list_with_timestep_adjustment:
                    adjusted_timestep = timestep - timestep_adjustment
                    if adjusted_timestep not in detected_values.keys():
                        detected_values[adjusted_timestep] = []
                    detected_values[adjusted_timestep] += [effect]
                    detected_values[adjusted_timestep] = list(set(detected_values[adjusted_timestep]))

            else:
                if adjusted_timestep < last_timestep and adjusted_timestep >= 0:
                    if adjusted_timestep not in detected_values.keys():
                        detected_values[adjusted_timestep] = []
                    detected_values[adjusted_timestep] += detected_single_effect
                    detected_values[adjusted_timestep] = list(set(detected_values[adjusted_timestep]))

            # add to velocity adjustment list, if needed
            if adjusted_timestep < last_timestep and adjusted_timestep >= 0:
                if adjusted_timestep not in velocity_adjustment_list.keys():
                    velocity_adjustment_list[adjusted_timestep] = set()
                velocity_adjustment_list[adjusted_timestep].update(velocity_single_adjustment)
            # --------------------------------------------------------------------------------------------------

        # run unknown effect detector
        prev_deltas = delta_timesteps_to_classes[timestep - 1] if timestep - 1 in delta_timesteps_to_classes else {}
        # detected_values[timestep] = unknown_effect_detector(
        #     delta_timesteps_to_classes[timestep],
        #     prev_deltas,
        #     detected_values[timestep],
        #     future_changed_instances,
        #     previous_state,
        #     current_state,
        #     player_classes,
        #     detected_conditions,
        #     timestep
        # )

        # ------------------------------------------------------------------------
        # NOTE(Sergio) Turn off shape_unknown_effect_detector since now we've got the
        #              occlusion detector
        # detected_values [timestep] = shape_unknown_effect_detector(
        #     detected_values[timestep],
        #     previous_state,
        #     current_state,
        #     player_classes,
        #     detected_conditions,
        #     timestep )
        # ------------------------------------------------------------------------

        state_props = state_action_history[idx][0]["props"]
        height, width = state_props["height"], state_props["width"]
        detected_values[timestep] = occlusion_detector(
            detected_values[timestep],
            previous_state,
            current_state,
            player_classes,
            detected_conditions,
            timestep,
            height,
            width,
            overlap_threshold=.05
        )
        detected_values[timestep] = list(set(detected_values[timestep]))


    return detected_values, velocity_adjustment_list


def unknown_effect_detector(
    current_class_deltas,
    prev_class_deltas,
    detected_values,
    changed_instances,
    previous_state,
    current_state,
    player_classes,
    detected_conditions,
    timestep
):
    """
    Detects cases which violate our current understanding of physics. Rules with this effect will used as either curiosity or loss states
    by the metacontroller
    """
    if detected_conditions == None:
        return detected_values

    candidate_classes = set()

    # find classes with high delta
    # HACK(GENERAL: hard coding - should delta variate?)
    delta_threshold = 4.0 # CONSISTENCY_PARAMS[FLAGS.consistency_params_idx]['CONSISTENCY_THRESHOLD']
    for c, d in current_class_deltas.items():
        if c not in prev_class_deltas:
            dE = 0.0
        else:
            dE = abs(d['delta'] - prev_class_deltas[c]['delta'])
        # check if dE exceeds threshold and if player object
        # TODO (ajay): clean up the detector if we proceed with agent object idea. we don't need candidate classes etc.
        if dE >= delta_threshold and c in player_classes:
            candidate_classes.add(c)

    # find classes whose objects change classes
    # for k, v in changed_instances.items():
        # if v[0]['class_name'] != v[1]['class_name']:
            # candidate_classes.add(v[0]['class_name'])

    # remove candidate classes which are present in detected effects
    effect_classes = []
    for e in detected_values:
        if isinstance(e.classes, list):
            effect_classes += e.classes
    effect_classes = set(effect_classes)

    cc = candidate_classes.copy()
    for c in cc:
        if c in effect_classes:
            # remove since another effect already explains this occurence
            candidate_classes.discard(c)
    del cc

    # Look for collision associated with unknown effect
    collisions_in_timestep = [c for c in detected_conditions[timestep] if c.name == "Collision"]
    for class_name in candidate_classes:
         for collision in collisions_in_timestep:
            other = None
            candidate_object = None
            did_candidate_collide = False
            for obj in collision.params:
                if obj.class_name == class_name:
                    candidate_object = obj
                    did_candidate_collide = True
                else:
                    other = obj

            if did_candidate_collide:
                try:
                    detected_values += [
                        Effect_Repr(
                            'Unknown',
                            [
                                ObjectClass(previous_state[candidate_object.id]),
                                ObjectClass(previous_state[other.id])
                            ]
                        )
                    ]
                    # logging.debug("SUCCESS")
                    # logging.debug(detected_values)
                except:
                    logging.debug("ERROR(100): in Unknown effect detection")
                    logging.debug("Collision: {}".format(collision))
                break

    return detected_values


def create_frame_from_state(s, objects_to_omit, height, width):
    img = np.zeros((height, width), dtype=np.uint8)
    for obj_id, obj in s.iteritems():
        if obj_id in objects_to_omit:
            continue

        # if obj["position"][0] <= 0 and obj["position"][1] <= 0:
        #     continue
        # TODO(JP): What is the explanation behind needing this displacement?
        x, vgdl_y = obj["bounding_rect"][0]
        y = (vgdl_y - height) * -1
        w, h = obj["bounding_rect_dimensions"]
        img[y : y + h, x : x + w] = 255.

    return img

def intersection_percentage(segmented_object, frame):
    """
    Returns the percentage of intersection between an object's sprite and the all
    the sprites drawn in a frame.
    """
    pixels_in_object = np.sum(segmented_object >= 255.)
    intersection = (segmented_object > 1) & (frame > 1)
    pixels_in_intersection = np.sum(intersection)

    # NOTE(JP): When an object is out side of the 2130 x 160 screen.
    # i.e. the ball in breakout in the ram state.
    if pixels_in_object <= 0:
        return 0.

    return pixels_in_intersection / float(pixels_in_object)

def occlusion_detector(
    detected_values,
    previous_state,
    current_state,
    player_classes,
    detected_conditions,
    timestep,
    height,
    width,
    overlap_threshold=.1
):
    """
    Detect whether an object is being occluded. We define occlusion as part of the
    object is either superimposed or occluded by the sprite of another object in
    the frame.
    """
    NON_PERCEIVED_OBJECTS = [-1, -2, -3, -4, -2001]

    for obj_id, obj in current_state.iteritems():

        # Only detect occlusions for the agent
        if obj["class_name"] not in player_classes:
            continue

        obj_ids_in_frame = set(current_state.keys())
        objects_to_omit = NON_PERCEIVED_OBJECTS + [obj_id]

        other_object_ids = obj_ids_in_frame - set(objects_to_omit)
        segmented_object = create_frame_from_state(
            current_state,
            list(other_object_ids),
            height,
            width
        )
        frame_without_object = create_frame_from_state(
            current_state,
            objects_to_omit,
            height,
            width
        )
        perc = intersection_percentage(segmented_object, frame_without_object)

        if perc > overlap_threshold:
            # logging.info("[OCCLUSION] {} object id {} class; occlusion percentage: {}".format(
            #     obj_id, obj["class_name"], perc
            # ))
            # display(frame_without_object)
            # display(segmented_object)
            detected_values += [
                Effect_Repr(
                    'Unknown',
                    [
                        ObjectClass(current_state[obj_id]),
                        ObjectClass(current_state[obj_id])
                    ]
                )
            ]
            # logging.debug("SUCCESS")
            # logging.debug(detected_values)

    return detected_values

def shape_unknown_effect_detector(
    detected_values,
    previous_state,
    current_state,
    player_classes,
    detected_conditions,
    timestep
):
    """
    Hello
    """
    # if detected_conditions == None:
    #     return detected_values

    # collisions_in_timestep = [c for c in detected_conditions[timestep] if c.name == "Collision"]

    # # Shape unknown effect
    # for obj_id, obj in current_state.iteritems():
    #     if obj["area_anomaly"]:
    #         class_name = obj["name"]

    #         did_candidate_collide = False
    #         for collision in collisions_in_timestep:
    #             other = None
    #             candidate_object = None

    #             for obj in collision.params:
    #                 if obj.class_name == class_name:
    #                     candidate_object = obj
    #                     did_candidate_collide = True
    #                 else:
    #                     other = obj

    #         if did_candidate_collide:
    #             try:
    #                 detected_values += [
    #                     Effect_Repr(
    #                         'Unknown',
    #                         [
    #                             ObjectClass(previous_state[candidate_object.id]),
    #                             ObjectClass(previous_state[other.id])
    #                         ]
    #                     )
    #                 ]
    #                 logging.debug("SUCCESS")
    #                 logging.debug(detected_values)
    #             except:
    #                 logging.debug("ERROR(101): in Unknown effect detection from area anomaly")
    #                 logging.debug("Collision: {}".format(collision))

    # Shape unknown effect
    for obj_id, obj in current_state.iteritems():
        if obj["area_anomaly"]:
            class_name = obj["name"]
            if class_name in player_classes:
                # detect only if obj at previous ts didn't have area anomaly
                # for pi in previous_state.values():
                #     if pi['class_name'] == class_name and not pi['area_anomaly']:
                #         # try:
                #         detected_values += [
                #             Effect_Repr(
                #                 'Unknown',
                #                 [
                #                     ObjectClass(current_state[obj["id"]]),
                #                     ObjectClass(current_state[obj["id"]])
                #                 ]
                #             )
                #         ]
                #         logging.debug("SUCCESS")
                #         logging.debug(detected_values)
                #         break

                # detect only if obj has some velocity and area anomaly
                if obj['back_velocity'][0] != 0 or obj['back_velocity'][1] != 0:
                    # try:
                    detected_values += [
                        Effect_Repr(
                            'Unknown',
                            [
                                ObjectClass(current_state[obj["id"]]),
                                ObjectClass(current_state[obj["id"]])
                            ]
                        )
                    ]
                    logging.debug("SUCCESS")
                    logging.debug(detected_values)
            # except:
            #     logging.debug("ERROR(101): in Unknown effect detection from area anomaly")
                # logging.debug("Collision: {}".format(collision))

    return detected_values

def kill_lossoflife_hack(
    detector,
    detected_single_effect,
    adjusted_timestep,
    lost_instances,
    player_classes
):
    """Hack the timestep where we detect Kill and LossOfLife for the Agent.

    TODO: we could apply it to the class that has a Keyboard controller.
    """
    adjustment_kill = 137
    adjustment_loss_of_life_si = 126
    adjustment_loss_of_life_breakout = 6
    _adjusted_timestep = adjusted_timestep

    # Exit if game is not SpaceInvaders
    if FLAGS.game_name == "SpaceInvaders":
        if detector == "Kill":
            if len(detected_single_effect) > 0:
                class_name = detected_single_effect[0].params[0].class_name
                if class_name in player_classes:
                    _adjusted_timestep = adjusted_timestep - adjustment_kill

            for key, val in lost_instances.items():
                if val["class_name"] in player_classes:
                    _adjusted_timestep = adjusted_timestep - adjustment_kill

        elif detector == "LossOfLife":
            if len(detected_single_effect) > 0:
                _adjusted_timestep = adjusted_timestep - adjustment_loss_of_life_si

    elif FLAGS.game_name == "Breakout":
        if detector == "LossOfLife":
            if len(detected_single_effect) > 0:
                _adjusted_timestep = adjusted_timestep - adjustment_loss_of_life_breakout

    return _adjusted_timestep

def state_differences(previous_state, current_state):
    '''
    Given the objects in the previous state and the current state, sorts objects
    by whether they were lost, created, changed, or unchanged. Each object is only in ONE of those
    groups. Also note that given the [key]:[value] mappings in the object dictionaries, each value
    must be a value type (not a reference) else this function may break.

    When this deals with a perception module, we CANNOT use keys to track objects (beyond what the perception
    interface tracks). Otherwise we will have error where VGDL thinks Blue transformed to Red is same object,
    and therefore not killed, whereas the perception interface would think that the object had gotten killed.
    '''
    previous_instances = set(previous_state)
    current_instances = set(current_state)

    lost_keys = previous_instances - current_instances
    new_keys = current_instances - previous_instances

    remaining_keys = previous_instances.intersection(current_instances)
    lost_instances = {key: previous_state[key] for key in lost_keys}
    new_instances = {key: current_state[key] for key in new_keys}

    changed_instances = {}
    unchanged_instances = {}

    # for persistent objects, sort by changed or unchanged
    for key in remaining_keys:
        past = previous_state[key]
        current = current_state[key]
        joint_keys = set(past).intersection(set(current))

        for val in joint_keys:
            if val == 'shape_mask':
                continue
            if val in ["mean_velocity", "velocity", "interpretable_velocity", "deceleration", "max_velocity"]:
                continue

            if past[val] != current[val]:
                changed_instances[key] = (past, current)

        if key not in changed_instances:
            unchanged_instances[key] = current

    return lost_instances, new_instances, changed_instances, unchanged_instances


def build_effects_mapping(mapping_func, lost_instances, changed_instances, unchanged_instances):
    '''
    Creates a mapping of [key]:[array of obj], where the object is a state object (dictionary). Used
    as a helper function for quick indexing by the detector functions.
    '''

    mapping_to_instances = {}

    # build mapping for deleted instances
    for elem in lost_instances.values():
        elem_color = mapping_func(elem)
        if elem_color in mapping_to_instances:
            mapping_to_instances[elem_color].append(elem)
        else:
            mapping_to_instances[elem_color] = [elem]

    # build mapping for changed instances
    for elem in changed_instances.values():
        elem_color = mapping_func(elem[0])
        if elem_color in mapping_to_instances:
            mapping_to_instances[elem_color].append(elem[0])
        else:
            mapping_to_instances[elem_color] = [elem[0]]

    # build mapping for unchanged instances
    for elem in unchanged_instances.values():
        elem_color = mapping_func(elem)
        if elem_color in mapping_to_instances:
            mapping_to_instances[elem_color].append(elem)
        else:
            mapping_to_instances[elem_color] = [elem]

    return mapping_to_instances


'''
The following functions identify effects and their parameters.
Each function is of the following form:

(lost_instances, new_instances, changed_instances, unchanged_instances)
-> (effects_list, velocity_adjustment_list)
'''

# HACK(GENERAL: Hard coding - Distance threshold)
def kill(lost_instances, new_instances, changed_instances, unchanged_instances, distance_threshold=30):
    '''
    If item was in lost instances, we assume it was killed. Note that this may not be true as we expand
    the set of possible effects. Loops through the lost_instances objects and creates the kill
    effect for each one. No need to adjust velocity.
    '''
    effects_list = []
    for key, val in lost_instances.items():
        class_name = val['class_name']
        p0 = val['position']

        # TODO(JP): Go over this fix with ajay.
        if val["existence_flag"] == "extrapolated" and val["extrapolation_step"] > 0:
            continue

        # check if any new instance has same class and is nearby
        killed = True
        for ni in new_instances.values() + [v[1] for v in changed_instances.values()]:
            if ni['class_name'] == class_name:
                p1 = ni['position']
                dist = math.sqrt((p0[0]-p1[0])**2 + (p0[1]-p1[1])**2)
                if dist < distance_threshold:
                    killed = False
                    break

        if killed == True:
            effects_list.append(Effect_Repr('Kill', [ObjectClass(val)]))

        # effects_list.append(Effect_Repr('Kill', [color_to_name(val['color'])]))
    return effects_list, []

# TODO(JP): Go over this fix with ajay.
def extrapolated_kill(lost_instances, new_instances, changed_instances, unchanged_instances, distance_threshold=30):
    '''
    Motivation: detect kill event at the correct timestep.
    We weren't accounting for extrapolation. This function considers how many steps the
    object was extrapolated and adjusts when the event was detected.
    '''
    effects_list = []
    effect_list_with_timestep_adjustment = []
    for key, val in lost_instances.items():
        if val["existence_flag"] == "extrapolated" and val["extrapolation_step"] > 0:
            effect = Effect_Repr('Kill', [ObjectClass(val)])
            effect_list_with_timestep_adjustment.append((effect, val["extrapolation_step"]))
    return effects_list, [], effect_list_with_timestep_adjustment

def clone(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    Given the set of new_instances, if a new instance is created atop an instance of the same
    type, we assume it has been cloned. No need to adjust velocity for newly created instance.
    '''
    effects_list = []

    # short circuit, no need to build (color -> objects) mapping if no new instances
    if len(new_instances) == 0:
        return effects_list, []

    # build (color -> objects) mapping for fast lookup
    color_to_instances = build_effects_mapping(lambda x: color_to_name(x['color']),
                                               lost_instances, changed_instances, unchanged_instances)

    # loop through new instances, checking if an object is atop same color objects
    for key, val in new_instances.items():
        instance_color = color_to_name(val['color'])
        instance_x, instance_y = val['position']
        if instance_color in color_to_instances:
            # check new object against objects of the same color
            for elem in color_to_instances[instance_color]:
                elem_x, elem_y = elem['position']
                if abs(instance_x - elem_x) < ERROR_EPSILON_PIXEL and abs(instance_y - elem_y) < ERROR_EPSILON_PIXEL:
                    effects_list.append(Effect_Repr(
                        'Clone', [ObjectClass(val)]))

                    # effects_list.append(Effect_Repr(
                    #     'Clone', [color_to_name(val['color'])]))

                    # if atop object, no need to search other objects of the same color
                    break

    return effects_list, []


def loss_of_life(previous_info, current_info):
    # TODO(JP): need to deal with the correct way to see if we lost lives or gained them.
    # embed()
    if "ale.lives" not in previous_info or "ale.lives" not in current_info:
        return [], []

    previous_lives = previous_info["ale.lives"]
    current_lives = current_info["ale.lives"]
    effects_list = []
    if previous_lives != current_lives and previous_lives != {}:
        effects_list.append(Effect_Repr('LossOfLife', [()]))
    return effects_list, []

def increase_ammo(previous_info, current_info):
    # TODO(JP): need to deal with the correct way to see if we lost lives or gained them.
    if "ammo" not in previous_info or "ammo" not in current_info:
        return [], []

    previous_ammo = previous_info["ammo"]
    current_ammo = current_info["ammo"]

    effects_list = []
    if previous_ammo < current_ammo and previous_ammo != {}:
        effects_list.append(Effect_Repr('IncreaseAmmo', [()]))
    return effects_list, []

def lose_game(current_done):
    effects_list = []
    if current_done:
        effects_list.append(Effect_Repr('LossOfLife', [()]))
        effects_list.append(Effect_Repr('LoseGame', [()]))
    return effects_list, []

def reward(reward):
    effects_list = []
    if reward != 0:
        effects_list.append(Effect_Repr('Reward', [(reward)]))
    return effects_list, []

def spawn_on_instance(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    Given the set of new_instances, if a new instance is created atop an instance of the another
    type, we assume it has been spawned on instance. No need to adjust velocity for newly created instance.
    '''

    effects_list = []
    location_to_instances = {}

    # short circuit, no need to build (position -> objects) mapping if no new instances
    if len(new_instances) == 0:
        return effects_list, []

    # build the (position -> objects) mapping
    location_to_instances = build_effects_mapping(lambda x: x['position'],
                                                  lost_instances, changed_instances, unchanged_instances)

    # loop through new instances, checking if an object is atop other color objects
    for current in new_instances.values():
        if current['position'] in location_to_instances:
            for elem in location_to_instances[current['position']]:
                effects_list.append(Effect_Repr('SpawnOnInstance', [
                                    ObjectClass(current), ObjectClass(elem)]))

                # effects_list.append(Effect_Repr('SpawnOnInstance', [color_to_name(
                #     current['color']), color_to_name(elem['color'])]))

    return effects_list, []

# may be a timestep ahead (in that detected one timestep too early:0)
# TODO: forward credit the effect


def reverse_direction(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If an item reverses direction (i.e. the normalized velocities are negatives of each other),
    we assume that the item has reversed direction). Only for 'changed_instances' items. No need to
    adjust the velocity of reverse direction objects as the velocity is factored into location.
    '''

    def normalize(position):
        ''' Normalize a position. '''
        norm = math.sqrt(position[0]**2 + position[1]**2)
        if norm == 0:
            return (0, 0)
        return (position[0] / norm, position[1] / norm)

    effects_list = []
    for (past, current) in changed_instances.values():
        # normalize velocities of forward and back velocities for changed instances
        norm_actual_x, norm_actual_y = normalize(current['forward_velocity'])
        norm_past_x, norm_past_y = normalize(current['back_velocity'])

        # for objects that aren't moving... perhaps this check is irrelevant given that objects changed
        if norm_actual_x == 0 and norm_actual_y == 0 and norm_past_x == 0 and norm_past_y == 0:
            continue

        # if x & y velocities negate each other, assume object has reversed direction
        if abs(norm_actual_x + norm_past_x) < ERROR_EPSILON_NORMED_VELOCITIES and abs(norm_actual_y + norm_past_y) < ERROR_EPSILON_NORMED_VELOCITIES:
            effects_list.append(Effect_Repr('ReverseDirection', [
                                ObjectClass(current)]))

            # effects_list.append(Effect_Repr('ReverseDirection', [
            #                     color_to_name(current['color'])]))
    return effects_list, []


def horizontal_teleport(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If an item moves to it's vertically negative location on the board, assume it has
    horizantally teleported. Only for changed instances items.

    We project out an object's location, and check if it is vertically negative to the current object's
    position (we do physics updates then rules in the execution flow).

    NOTE: Must adjust the velocity as objects are teleporting.
    '''

    def check_single(past, current):
        if past['position'][1] == 0:
            return False
        past_moved_position_y = past['position'][1] + \
            past['back_velocity'][1] * TIMESTEP_LENGTH
        return abs(past_moved_position_y + current['position'][1]) < ERROR_EPSILON_PIXEL

    velocity_single_adjustment = set()
    effects_list = []
    for changed_key in changed_instances:
        past, current = changed_instances[changed_key]
        if check_single(past, current):
            effects_list.append(Effect_Repr('HorizontalTeleport', [
                                ObjectClass(current)]))

            # effects_list.append(Effect_Repr('HorizontalTeleport', [
            #                     color_to_name(current['color'])]))
            velocity_single_adjustment.add(changed_key)

    return effects_list, velocity_single_adjustment


def vertical_teleport(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If an item moves to it's horizantally negative location on the board, assume it has
    vertical teleported. Only for changed instances items.

    We project out an object's location, and check if it is horizantally negative to the current object's
    position (we do physics updates then rules in the execution flow).

    NOTE: Must adjust the velocity as objects are teleporting.
    '''

    def check_single(past, current):
        if past['position'][0] == 0:
            return False
        past_moved_position_x = past['position'][0] + \
            past['back_velocity'][0] * TIMESTEP_LENGTH
        return abs(past_moved_position_x + current['position'][0]) < ERROR_EPSILON_PIXEL

    velocity_single_adjustment = set()
    effects_list = []
    for changed_key in changed_instances:
        past, current = changed_instances[changed_key]
        if check_single(past, current):
            effects_list.append(Effect_Repr('VerticalTeleport', [
                                ObjectClass(current)]))

            # effects_list.append(Effect_Repr('VerticalTeleport', [
            #                     color_to_name(current['color'])]))
            velocity_single_adjustment.add(changed_key)
    return effects_list, velocity_single_adjustment


def teleport(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If an item moves to another object on the board, assume it has teleported.

    NOTE: Must adjust the velocity as objects are teleporting.
    '''

    velocity_single_adjustment = set()
    effects_list = []

    for changed_key in changed_instances:

        # grab current position of object
        past, current = changed_instances[changed_key]
        actual_x, actual_y = current['position']

        # if object is atop an unchanged instance of a different color, it has teleported
        for unchanged_key, val in unchanged_instances.items():
            if current['color'] == val['color']:
                continue
            item_x, item_y = val['position']
            if abs(actual_x - item_x) < ERROR_EPSILON_PIXEL and abs(actual_y - item_y) < ERROR_EPSILON_PIXEL:
                effects_list.append(Effect_Repr('Teleport', [ObjectClass(
                    current), ObjectClass(val)]))

                # effects_list.append(Effect_Repr('Teleport', [color_to_name(
                #     current['color']), color_to_name(val['color'])]))
                velocity_single_adjustment.add(changed_key)

    return effects_list, velocity_single_adjustment


def spawn_on_class(lost_instances, new_instances, changed_instances, unchanged_instances, source_spawn_to_position):
    """
    Given the set of new_instances, if a new instance is created atop an instance of the another type, we assume it has been
    spawned. If there are multiple instances of spawning from the same type of objects at different locations (by type of object,
    we mean the color of the new instance and the color of the other instance are the same between locations), we assume it has
    been randomly spawned

    NOTE: this method takes five arguments instead of four. The last argument allows it to keep tracking of spawning across
    all timesteps. May change this to a having the SpawnOnClass detector be the same as the spawn detector, and then having
    the responsibility for figuring out which of the two it is rest with some higher-level function that can look at multiple
    timesteps.
    """
    effects_list = []
    location_to_instances = {}

    # short circuit, no need to build (position -> objects) mapping if no new instances
    if len(new_instances) == 0:
        return effects_list, []

    # build the (position -> objects) mapping
    location_to_instances = build_effects_mapping(lambda x: x['position'],
                                                  lost_instances, changed_instances, unchanged_instances)

    # dictionary maps tuples of (source color, spawn color) to sets of locations of the events for this timestep only
    current_spawn_events = {}

    # loop through new instances, checking if an object is atop other color objects
    for current in new_instances.values():
        if current['position'] in location_to_instances:
            for elem in location_to_instances[current['position']]:
                # adds position to the set of positions associated with this source color and spawn color
                source_spawn_to_position.setdefault((ObjectClass(
                    current), ObjectClass(elem)), set()).add(current['position'])
                current_spawn_events.setdefault((ObjectClass(
                    current), ObjectClass(elem)), set()).add(current['position'])

                # source_spawn_to_position.setdefault((color_to_name(
                #     current['color']), color_to_name(elem['color'])), set()).add(current['position'])
                # current_spawn_events.setdefault((color_to_name(
                #     current['color']), color_to_name(elem['color'])), set()).add(current['position'])

    # loop through source_spawn_to_position and add to effect list any spawn events that happened between the same type of
    # object at different locations
    for source_spawn, positions in current_spawn_events.items():
        if len(positions) < len(source_spawn_to_position[source_spawn]):
            effects_list.append(Effect_Repr(
                'SpawnOnClass', [source_spawn[0], source_spawn[1]]))

    return effects_list, []


def spawn_at_location(lost_instances, new_instances, changed_instances, unchanged_instances, spawn_to_position):
    '''
    If there are new instances, we assume they have been randomly spawned from a specific region. This detector keeps track of all new
    instances and calculates a bounding box that can fit all of the spawned objects.

    '''
    effects_list = []
    if len(new_instances) == 0:
        return effects_list, []

    current_spawn_events = []

    for current in new_instances.values():
        color = color_to_name(current['color'])
        if 'orientation' in current:
            orientation = current['orientation']
        else:
            orientation = 0
        x, y = current['position']

        spawn_to_position.setdefault(
            (color, orientation), []).append((current['position']))
        current_spawn_events.append((color, orientation))

        # spawn at this one specific location
        # effects_list.append(Effect_Repr('SpawnAtLocation', [color, (x, y), (x, y), orientation]))
        effects_list.append(Effect_Repr('SpawnAtLocation', [
                            ObjectClass(current), (x, y), (x, y), orientation]))

    for color_orientation in current_spawn_events:
        positions = spawn_to_position[color_orientation]
        x = set(position[0] for position in positions)
        y = set(position[1] for position in positions)

        # spawn in the bounding box
        effects_list.append(Effect_Repr('SpawnAtLocation', [
                            color_orientation[0], (min(x), max(y)), (max(x), min(y)), color_orientation[1]]))

    return effects_list, []


def inelastic_wall_collision(previous_instances, future_instances, past_instances, collisions):
    def magsign(v):
        """return magnitude and sign of vector
        """
        mag = v[0] * v[0] + v[1] * v[1]
        if v != (0,0):
            sign = 1 if (v[0] >= 0 and v[1] >= 0) else -1
        else:
            sign = 0
        return mag, sign

    effects_list = []

    for collision in collisions:
        # get class name and id for colliding objects
        object_1 = collision.params[0]
        object_2= collision.params[1]

        # if atleast one object is not present in the future, continue
        if object_1.id not in future_instances.keys() or object_2.id not in future_instances.keys():
            continue

        if object_1.id not in past_instances.keys() or object_2.id not in past_instances.keys():
            continue

        EOS_classes = ['-1','-2','-3','-4']
        if object_1.class_name in EOS_classes or object_2.class_name in EOS_classes:
            continue

        # if neither object is moving at time of collision, continue
        if previous_instances[object_1.id]['back_velocity'] != (0,0):
            if previous_instances[object_2.id]['back_velocity'] != (0,0):
                continue
            else:
                moving_previous = previous_instances[object_1.id]
                moving_future = future_instances[object_1.id]
                moving_past = past_instances[object_1.id]
                stat_previous = previous_instances[object_2.id]
                stat_future = future_instances[object_2.id]
                stat_past = past_instances[object_2.id]
        else:
            moving_previous = previous_instances[object_2.id]
            moving_future = future_instances[object_2.id]
            moving_past = past_instances[object_2.id]
            stat_previous = previous_instances[object_1.id]
            stat_future = future_instances[object_1.id]
            stat_past = past_instances[object_1.id]

        # if moving object size changes in the future, continue
        moving_area_changes = not(np.sum(moving_previous['shape_mask']) == np.sum(moving_future['shape_mask']) == np.sum(moving_past['shape_mask']))
        stat_area_changes = not(np.sum(stat_previous['shape_mask']) == np.sum(stat_future['shape_mask']) == np.sum(stat_past['shape_mask']))
        if moving_area_changes or stat_area_changes:
            continue

        # moving object is moving in the same direction with lesser magnitude, add effect
        previous_velocity, previous_sign = magsign(moving_previous['back_velocity'])
        future_velocity, future_sign = magsign(moving_future['back_velocity'])
        # if previous_sign * future_sign >= 0 and future_velocity <= previous_velocity:
        if previous_velocity != 0.0 and future_velocity == 0.0:
            # add effect to list
            effects_list.append(Effect_Repr('InelasticWallCollision', [ObjectClass(moving_previous), ObjectClass(stat_previous)]))
            effects_list.append(Effect_Repr('SetPosition', [ObjectClass(moving_previous), moving_previous['position']]))

    return effects_list, []

def bounce(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If two objects collided, this method determines whether it was a bounce based on the incoming angle between the moving object's previous
    back_velocity and the stationary object and the outgoing angle between the moving object's current forward_velocity and the stationary object. If the
    difference in angles is less than some epsilon, it is considered a bounce.

    NOTE: Right now this method only looks at collisions between a moving object and a stationary object, not two moving objects. Also
    angled walls don't work perfectly because the collision detector in condition_detectors.py treats all rectangles as vertical or
    horizontal.
    '''

    def normalize(position):
        ''' Normalize a position. '''
        norm = math.sqrt(position[0]**2 + position[1]**2)
        if norm == 0:
            return (0, 0)
        return (position[0] / norm, position[1] / norm)

    def intersection(position_1, slope_1, position_2, slope_2):
        ''' Find the intersection of two lines given a point from each and their slopes'''
        if slope_1 == slope_2:
            return None

        x_1, y_1 = position_1
        x_2, y_2 = position_2

        # calculating b_1 and b_2 which are the y-intercepts of the two equations
        b_1 = y_1 - slope_1 * x_1
        b_2 = y_2 - slope_2 * x_2

        x = (b_2 - b_1) / (slope_1 - slope_2)
        y = slope_1 * x + b_1

        return (x, y)

    def distance(one, two):
        ''' returns the distance between two points'''
        return ((one[0] - two[0])**2 + (one[1] - two[1])**2)**0.5

    def find_wall(position_1, slope_1, position_2, slope_2, top, left, bottom, right, angle):
        '''
        returns a tuple of length four that gives the intersection points of the ball's previous and current paths
        with the wall and the two endpoints of the corresponding wall.
        '''
        intersection_point = []
        min_distance = float('inf')

        # wall_1 gives slope of wall perpendicular to the angle and wall_2 gives slope of the wall given by angle
        wall_1 = math.tan(math.pi/2 - angle)
        wall_2 = math.tan(angle)

        # intersect_bl maps the intersection of the of the balls previous and current paths to the endpoints of the bottom left wall, etc.
        intersect_bl = {(intersection(position_1, slope_1, left, wall_1), intersection(
            position_2, slope_2, left, wall_1)): (left, bottom)}
        intersect_br = {(intersection(position_1, slope_1, right, wall_2), intersection(
            position_2, slope_2, right, wall_2)): (bottom, right)}
        intersect_tl = {(intersection(position_1, slope_1, left, wall_2), intersection(
            position_2, slope_2, left, wall_2)): (left, top)}
        intersect_tr = {(intersection(position_1, slope_1, right, wall_1), intersection(
            position_2, slope_2, right, wall_1)): (top, right)}

        # figure out which intersection point was between the endpoints of the wall (possible collision) and was the closest to the
        # ball's starting position.
        for wall in [intersect_bl, intersect_br, intersect_tl, intersect_tr]:
            for intersect, endpoints in wall.items():
                if intersect[0] is not None and intersect[1] is not None:
                    # gives the x and y coordinates of the point of collision if the incoming and outgoing angles are the same. Otherwise, it's off
                    # but should be close enough. maybe check up on this later.
                    collision_x = (intersect[0][0]+intersect[1][0])/2
                    collision_y = (intersect[0][1]+intersect[1][1])/2

                    min_y, max_y = min(endpoints[0][1], endpoints[1][1]), max(
                        endpoints[0][1], endpoints[1][1])

                    if collision_x >= endpoints[0][0] and collision_x <= endpoints[1][0] and collision_y >= min_y and collision_y <= max_y:
                        if distance(position_1, intersect[0]) < min_distance:
                            min_distance = distance(position_1, intersect[0])
                            if intersect[0][0] < endpoints[0][0] or intersect[1][0] > endpoints[1][0]:
                                endpoints = (endpoints[1], endpoints[0])

                            intersection_point = intersect + endpoints

        return intersection_point

    def calculate_angle(a, b, c):
        ''' returns the angle given three points where a is the vertex'''
        v_1 = [b[0]-a[0], b[1]-a[1]]
        v_2 = [c[0]-a[0], c[1]-a[1]]

        return math.acos((v_1[0]*v_2[0]+v_1[1]*v_2[1])/distance(v_1, [0, 0])/distance(v_2, [0, 0]))

    effects_list = []

    # find collisions
    instances = {}
    for i in [lost_instances, new_instances, unchanged_instances]:
        instances.update(i)
    for key, val in changed_instances.items():
        instances[key] = val[0]
    collisions = collision(instances, True)

    for (object_1, object_2) in collisions:
        # if neither objects were in changed instances, continue.
        if object_1 not in changed_instances.keys() and object_2 not in changed_instances.keys():
            continue

        # both objects are moving
        if object_1 in changed_instances.keys() and object_2 in changed_instances.keys() and changed_instances[object_1][1]['forward_velocity'] != (0, 0) and changed_instances[object_2][1]['forward_velocity'] != (0, 0):
            pass

        else:
            if object_1 in changed_instances.keys() and object_2 in changed_instances.keys():
                if changed_instances[object_1][1]['forward_velocity'] != (0, 0):
                    moving = changed_instances[object_1]
                    stationary = changed_instances[object_2][0]
                elif changed_instances[object_2][1]['forward_velocity'] != (0, 0):
                    moving = changed_instances[object_2]
                    stationary = changed_instances[object_1][0]
                # neither object is moving
                else:
                    continue
            elif object_1 in changed_instances.keys():
                moving = changed_instances[object_1]
                stationary = instances[object_2]
            elif object_2 in changed_instances.keys():
                moving = changed_instances[object_2]
                stationary = instances[object_1]
            else:
                continue

            norm_past_x, norm_past_y = normalize(moving[0]['back_velocity'])
            norm_current_x, norm_current_y = normalize(
                moving[1]['forward_velocity'])

            # not a bounce if it wasn't initally moving or stopped moving
            if norm_past_x == 0 and norm_past_y == 0 or norm_current_x == 0 and norm_current_y == 0:
                continue

            # if both horizontal and vertical velocities are the same, then it didn't change direction so it didn't bounce
            if (abs(norm_past_x - norm_current_x) < ERROR_EPSILON_NORMED_VELOCITIES and abs(norm_past_y - norm_current_y) < ERROR_EPSILON_NORMED_VELOCITIES):
                continue

            # to avoid division by zero error
            if norm_past_x == 0:
                norm_past_x = 1e-10
            if norm_current_x == 0:
                norm_current_x = 1e-10

            past_slope = norm_past_y / norm_past_x
            current_slope = norm_current_y / norm_current_x

            if 'orientation' in stationary:
                angle = math.radians(stationary['orientation'])
            else:
                angle = 0

            # stationary object bounding rectangle top left and bottom right
            br_top_left = stationary['bounding_rect'][0]
            br_bottom_right = stationary['bounding_rect'][1]

            # height and width of the bounding rectangle of the stationary objecct
            height = br_top_left[1] - br_bottom_right[1]
            width = br_bottom_right[0] - br_top_left[0]

            # m stores the x distance between the top left and the top vertex of the stationary object.
            # n stores the y distance between the top left and the left vertex of the stationary object.
            m = (height * math.tan(angle) - width) / (math.tan(angle) ** 2 - 1)
            n = m * math.tan(angle)

            # top gives the vertex of the stationary object that intersects with the top side of the bounding rectangle, etc.
            top = (br_top_left[0] + m, br_top_left[1])
            left = (br_top_left[0], br_top_left[1] - n)
            bottom = (br_bottom_right[0] - m, br_bottom_right[1])
            right = (br_bottom_right[0], br_bottom_right[1] + n)

            # find the intersection points of the ball's previous and current paths with the wall and the corresponding endpoints of the wall
            intersection_wall = find_wall(
                moving[0]['position'], past_slope, moving[1]['position'], current_slope, top, left, bottom, right, angle)

            if intersection_wall == []:
                continue

            intersection_point_1 = intersection_wall[0]
            intersection_point_2 = intersection_wall[1]
            endpoint_1 = intersection_wall[2]
            endpoint_2 = intersection_wall[3]

            # this is to avoid division by zero.
            # NOTE: might not be the best solution because we won't be to detect bounces off of corners of objects. Check this later.
            if intersection_point_1 == endpoint_1 or intersection_point_2 == endpoint_2:
                continue

            incoming_angle = calculate_angle(
                intersection_point_1, endpoint_1, moving[0]['position'])
            outgoing_angle = calculate_angle(
                intersection_point_2, endpoint_2, moving[1]['position'])

            if abs(outgoing_angle - incoming_angle) < ERROR_EPSILON_ANGLE:
                effects_list.append(Effect_Repr('Bounce', [ObjectClass(
                    moving[0]), round(abs(outgoing_angle - incoming_angle), 4)]))

                # effects_list.append(Effect_Repr('Bounce', [color_to_name(moving[0]['color']), round(abs(outgoing_angle - incoming_angle), 4)]))

    return effects_list, []


def pull_with(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If two moving objects of different types (different colors) have the same x velocity and y velocity, then assume that one is
    pulling the other.
    '''
    effects_list = []

    instances = list(lost_instances.values())
    for key, val in changed_instances.items():
        instances.append(val[1])

    for i in range(len(instances)):
        for j in range(i+1, len(instances)):
            object_1 = instances[i]
            object_2 = instances[j]

            # should objects of the same color be allowed to pull with?
            if object_1['color'] == object_2['color']:
                continue

            if object_1['back_velocity'] == (0, 0) or object_2['back_velocity'] == (0, 0):
                continue

            x_difference = abs(
                object_1['back_velocity'][0] - object_2['back_velocity'][0])
            y_difference = abs(
                object_1['back_velocity'][1] - object_2['back_velocity'][1])

            if x_difference <= ERROR_EPSILON_VELOCITIES and y_difference <= ERROR_EPSILON_VELOCITIES:
                effects_list.append(Effect_Repr(
                    'PullWith', [ObjectClass(object_1), ObjectClass(object_2)]))
                effects_list.append(Effect_Repr(
                    'PullWith', [ObjectClass(object_2), ObjectClass(object_1)]))
                # effects_list.append(Effect_Repr('PullWith', [color_to_name(object_1['color']), color_to_name(object_2['color'])]))
                # effects_list.append(Effect_Repr('PullWith', [color_to_name(object_2['color']), color_to_name(object_1['color'])]))

    return effects_list, []


def change_orientation(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    If the object's orientation has changed, determine the increase in angle in degrees.
    '''
    effects_list = []

    for elem in changed_instances.values():
        if 'orientation' not in elem[0] or 'orientation' not in elem[1]:
            continue

        previous_orientation = elem[0]['orientation']
        current_orientation = elem[1]['orientation']

        if previous_orientation != current_orientation:
            change = (current_orientation - previous_orientation) % 360
            effects_list.append(Effect_Repr('ChangeOrientation', [
                                ObjectClass(elem[0]), change]))

            # effects_list.append(Effect_Repr('ChangeOrientation', [color_to_name(elem[0]['color']), change]))

    return effects_list, []

def set_position(lost_instances, new_instances, changed_instances, unchanged_instances):
    '''
    TODO(JP): Not clear if need an effect detector for this effect? Do we?
    '''
    effects_list = []
    # NOTE(JP): This is empty.
    return effects_list, []

# effect_clusters = [('kill'), ('clone', 'spawn_on_instance', 'spawn_on_class', 'spawn_at_location'), ('teleport', 'horizontal_teleport'), ('teleport', 'vertical_teleport'), ('reverse_direction', 'bounce', 'change_orientation'), ('pull_with')]


effect_clusters = {
    'Kill': 'destruction',
    'ExtrapolatedKill': 'destruction',
    'LossOfLife': 'loss',
    'Clone': 'creation',
    'SpawnOnInstance': 'creation',
    'SpawnOnClass': 'creation',
    'SpawnAtLocation': 'creation',
    'Teleport': 'teleportation',
    'HorizontalTeleport': 'teleportation',
    'VerticalTeleport': 'teleportation',
    'ReverseDirection': 'direction_change',
    'Bounce': 'direction_change',
    'ChangeOrientation': 'direction_change',
    # 'PullWith': 'displacement',
    'Reward': 'increment',
    "SetPosition": "displacement",
    'InelasticWallCollision': "displacement",
    "Unknown": "displacement",
    "LoseGame": "loss",
    "IncreaseAmmo": "increment",
}

hierarchy_dict = {
    # 'Clone': clone,
    # 'HorizontalTeleport': horizontal_teleport,
    # 'VerticalTeleport': vertical_teleport,
    # 'teleport': teleport,
    # 'SpawnOnInstance': spawn_on_instance,
    # 'ReverseDirection': reverse_direction,
    # 'SpawnOnClass': spawn_on_class,
    # 'Bounce': bounce,
    # 'SpawnAtLocation': spawn_at_location,
    # 'PullWith': pull_with,
    # 'ChangeOrientation': change_orientation,
    'Kill': kill,
    'LossOfLife': loss_of_life,
    # "IncreaseAmmo": increase_ammo,
    'Reward': reward,
    # 'InelasticWallCollision': inelastic_wall_collision,
    #'LoseGame': lose_game,
    # "SetPosition": set_position,
    "ExtrapolatedKill": extrapolated_kill,
    # [OCCLUSION] Unknown: unknown,
}

# TODO (Ajay): We might also want to add a DampedCollision effect
collision_effects = {
    # 'InelasticWallCollision': inelastic_wall_collision
}

effect_timestep_adjustments = {
    'Kill': 0,
    "ExtrapolatedKill": 0,
    'Clone': 0,
    'HorizontalTeleport': 0,
    'VerticalTeleport': 0,
    'Teleport': 0,
    'SpawnOnInstance': 0,
    'ReverseDirection': 1,
    'SpawnOnClass': 0,
    'Bounce': 0,
    'SpawnAtLocation': 0,
    'PullWith': 0,
    'ChangeOrientation': 0,
    'LossOfLife': 0,
    "IncreaseAmmo": 0,
    'Reward': 0,
    'InelasticWallCollision': 0,
    'SetPosition': 0,
    'Unknown': 0,
    "LoseGame": 0,
}


# normal vs filtered effects (normal for existence, filtered for movement)
use_filtered_effects = {
    'Kill': False,
    'Clone': False,
    'HorizontalTeleport': True,
    'VerticalTTrueeleport': True,
    'Teleport': True,
    'SpawnOnInstance': False,
    'ReverseDirection': True,
    'SpawnOnClass': False,
    'Bounce': True,
    'SpawnAtLocation': False,
    'PullWith': True,
    'ChangeOrientation': True,
    'LossOfLife': False,
    "IncreaseAmmo": False,
    'Reward': False,
    'InelasticWallCollision': True,
    'SetPosition': False,
    "LoseGame": False,
}

if __name__ == '__main__':
    def intersection(position_1, slope_1, position_2, slope_2):
        ''' Find the intersection of two lines given a point from each and their slopes'''
        x_1, y_1 = position_1
        x_2, y_2 = position_2

        # calculating b_1 and b_2 which are the y-intercepts of the two equations
        b_1 = y_1 - slope_1 * x_1
        b_2 = y_2 - slope_2 * x_2

        if slope_1 > 1e10:
            x = x_1
            y = slope_2 * x + b_2

        elif slope_2 > 1e10:
            x = x_2
            y = slope_1 * x + b_1

        else:
            x = (b_2 - b_1) / (slope_1 - slope_2)
            y = slope_1 * x + b_1

        return (x, y)
