"""
class_profiler.py
---


"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from typing import Counter
import math

# Third party
from absl import logging
from absl import flags
from IPython import embed
import numpy as np
from pprint import pprint


FLAGS = flags.FLAGS

#####################
#                   #
#   Class Profiler  #
#                   #
#####################


class ClassProfiler(object):
    """A class that will keep descriptive statistics about different classes in the SAH."""

    def __init__(self):
        self.class_to_data = {}
        self.class_to_profile = {}
        self.internal_timestep = 0

    def get_class_profile(self, class_name):
        if class_name in self.class_to_profile:
            return self.class_to_profile[class_name]
        else:
            # raise Exception
            return init_class_profiler()

    def get_class_profiler(self):
        return self.class_to_profile

    def ingest(
        self,
        state,
    ):
        """Process a state from the SAH.

        The ingest of Class Profiler does the following:
            1. Process all objects in the state.
            2. Process all collisions on objects.
            3. Update the class profiles.
        """
        # Track what classes are present in the state.
        classes_in_state = set()

        # Ingest all object in the state
        for _, obj in state["instances"].iteritems():
            process_object(obj, self.class_to_data, classes_in_state)

        # Process observed collisions on objects
        # iterate over detected conditions and effects.
        # count the number of times certain objects were involved in each event.
        pass

        # Update stats on the classes present in the state.
        for c in classes_in_state:
            update_class_profile(c, self.class_to_profile, self.class_to_data)

        # DEBUG(JP): Print
        self.internal_timestep += 1
        # if self.internal_timestep % 50 == 0:
        #     logging.debug("="*50)
        #     logging.debug(" "*15 + "class_to_profile")
        #     logging.debug("="*50)
        #     logging.info(self.class_to_profile)
        #     print
        #     logging.debug(" "*15 + "class_to_data")
        #     logging.info(self.class_to_data)
        #     logging.debug("="*50)


def process_object(obj, class_to_data, classes_in_state):
    """
    The function above consists of a few steps:
        1. Get the class name of the object.
        2. If the class name is not in the class_to_data dictionary, create a
        new entry for it.
        3. Increment the number of observed objects for that class.
        4. If the deceleration is negative, increment the number of observed
        decelerations for that class.
        5. If the deceleration is negative, increment the cumulative deceleration for
        that class.
        6. If the object has a velocity, get the magnitude of the velocity and update
        the max velocity for that class.

    Args:
        obj ([type]): [description]
        class_to_data ([type]): [description]
        classes_in_state ([type]): [description]
    """
    class_name = obj["class_name"]

    if class_name not in class_to_data:
        class_to_data[class_name] = init_class_data()

    class_object = class_to_data[class_name]

    if class_name not in classes_in_state:
        classes_in_state.add(class_name)
        class_object["timesteps_where_class_was_present"] += 1

    class_object["num_observed_objects"] += 1

    record_deceleration(class_object, obj)
    record_min_max_positions(class_object, obj)

    # TODO(JP): I probably need to do something more complicated like give me the
    # max velocity removing the outliers. Not really if we are only going to use it
    # for the paddle, but it would be thecorrect thing to do.
    if "interpretable_velocity" in obj.keys():
        vel_x, vel_y = obj["interpretable_velocity"] / 100.0
        velocity_magnitude_x = abs(vel_x)
        if velocity_magnitude_x > class_object["max_velocity_x"]:
            class_object["max_velocity_x"] = velocity_magnitude_x
        velocity_magnitude_y = abs(vel_y)
        if velocity_magnitude_y > class_object["max_velocity_y"]:
            class_object["max_velocity_y"] = velocity_magnitude_y


def record_deceleration(class_object, obj):
    if obj["deceleration"][0] < 0:
        class_object["deceleration_x_num_obs"] += 1
        class_object["deceleration_x_cum"] += obj["deceleration"][0]
        class_object["deceleration_x_counter"][obj["deceleration"][0]] += 1
        # class_object["velocity_x_counter"][obj["interpretable_velocity"][0]] += 1

    if obj["deceleration"][1] < 0:
        class_object["deceleration_y_num_obs"] += 1
        class_object["deceleration_y_cum"] += obj["deceleration"][1]
        class_object["deceleration_y_counter"][obj["deceleration"][1]] += 1
        # class_object["velocity_y_counter"][obj["interpretable_velocity"][1]] += 1


def record_min_max_positions(class_object, obj):

    min_x_pos_obj = min(obj["bounding_rect"][0][0], obj["bounding_rect"][1][0])
    class_object["min_x_position"] = min(min_x_pos_obj, class_object["min_x_position"])

    max_x_pos_obj = max(obj["bounding_rect"][0][0], obj["bounding_rect"][1][0])
    class_object["max_x_position"] = max(max_x_pos_obj, class_object["max_x_position"])

    min_y_pos_obj = min(obj["bounding_rect"][0][1], obj["bounding_rect"][1][1])
    class_object["min_y_position"] = min(min_y_pos_obj, class_object["min_y_position"])

    max_y_pos_obj = max(obj["bounding_rect"][0][1], obj["bounding_rect"][1][1])
    class_object["max_y_position"] = max(max_y_pos_obj, class_object["max_y_position"])


def update_class_profile(class_name, class_to_profile, class_to_data):
    if class_name not in class_to_profile:
        class_to_profile[class_name] = init_class_profiler()

    data = class_to_data[class_name]
    profile = class_to_profile[class_name]

    if data["deceleration_x_num_obs"]:
        mean_deceleration_x = (
            data["deceleration_x_cum"] / data["deceleration_x_num_obs"]
        )
        profile["mean_deceleration_x"] = mean_deceleration_x
        aux = mean_deceleration_x / data["max_velocity_x"]
        damping_ratio_x = math.ceil(aux * 20.0) / 20.0
        if damping_ratio_x < 0 and damping_ratio_x >= -1 :
            profile["damping_ratio_x"] = damping_ratio_x

    if data["deceleration_y_num_obs"]:
        mean_deceleration_y = (
            data["deceleration_y_cum"] / data["deceleration_y_num_obs"]
        )
        profile["mean_deceleration_y"] = mean_deceleration_y
        aux = mean_deceleration_y / data["max_velocity_y"]
        damping_ratio_y = math.ceil(aux * 20.0) / 20.0
        if damping_ratio_y < 0 and damping_ratio_y >= -1 :
            profile["damping_ratio_y"] = damping_ratio_y

    profile["movement_bounding_rectangle"] = [
        [data["min_x_position"], data["max_y_position"]],
        [data["max_x_position"], data["min_y_position"]],
    ]


def init_class_data():
    return {
        "timesteps_where_class_was_present": 0,  #  DONE
        "num_observed_objects": 0,  # TODO
        "deceleration_x_cum": 0.0,
        "deceleration_x_num_obs": 0,
        "deceleration_x_counter": Counter(),
        "max_velocity_x": 0.0,  # TODO
        "deceleration_x_ratio": Counter(),
        "velocity_x_counter": Counter(),
        "deceleration_y_cum": 0.0,
        "deceleration_y_num_obs": 0,
        "deceleration_y_counter": Counter(),
        "max_velocity_y": 0.0,  # TODO
        "deceleration_y_ratio": Counter(),
        "velocity_y_counter": Counter(),
        "min_x_position": 1000000,
        "max_x_position": -100000,
        "min_y_position": 1000000,
        "max_y_position": -100000,
        "moving_cooldowns_counter": Counter(),  # TODO
        "collisions": 0,  # TODO
        "physics_collisions": 0,  # TODO
        "sprite_counter": Counter(),  # TODO
        "bounding_boxes": Counter(),  # TODO
    }


def init_class_profiler():
    return {
        # "timesteps_where_class_was_present": 0,  #  DONE
        # "num_observed_objects": 0,  # TODO
        "damping_ratio_x": 0.0,
        "damping_ratio_y": 0.0,
        # "moving_cooldowns_counter": Counter(),  # TODO
        # "collisions": 0,  # TODO
        # "physics_collisions": 0,  # TODO
        # "sprite_counter": Counter(),  # TODO
        # "bounding_boxes": Counter(),  # TODO
        # TODO: Minimum requirement:
        # "cooldown_params": self.moving_cooldowns,
        # "cooldown_counter": self.moving_cooldowns_counter,
        # "shape_name": "rect", # TODO(JP): eventually
        # "moves": self.moves,
        # "perc_class_presence_in_game": self.perc_class_presence_in_game,
    }


"""
Things we want to know about a class.

1. cooldown counter
2. cooldown params
3. whether it moves
4. perc class presence in the game
shape_name
Most common sprite
daping coefficient
Solid objects
"""
