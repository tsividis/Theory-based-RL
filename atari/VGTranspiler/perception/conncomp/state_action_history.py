"""
state_action_history.py
-----
NOTE(JP): We can use a class to encapsulate SAH.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library

from collections import OrderedDict, defaultdict

# Third Party
from absl import app
from absl import flags
from absl import logging
import numpy as np

# Local
from perception.conncomp.utils import hsv2rgb
from perception.conncomp.interpolation import generate_trajectories
from inference.detection_engine import calc_intertemp_properties, calc_intertemp_properties_last_state


#####################
#                   #
#     Functions     #
#                   #
#####################

def alternate_trajectory_to_sah(trajectory, detected_conditions, detected_effect, sah, **kwargs):
    """Convert interpolated trajectory to list of state-action tuples.

    Args:
        trajectory (list): interpolated trajectory
    detected_conditions (dict): timesteps to conditions.
        detected_conditions (dict): timesteps to effects.
        sah (list): previous sah which will be updated.
        kwargs (dict): keyword arguments including - label_to_hue, agent_froze and world froze.

    Returns:
        list: list of (state, action) tuples. Previous sah + new (state,action) tuples
    """
    # NOTE(JP):
    # Discard at most the last 5 steps in the SAH.
    # This allows interpolated objects that have been interpolated
    # for max 5 steps to be incorporated into the SAH.
    WINDOW = 5
    window = min(len(sah), WINDOW)
    sah = sah[:-window]

    # If SAH is the same size as trajectory, no update on sah needed
    if len(sah) < len(trajectory):

        for timestep in range(len(sah),len(trajectory)):
            state = trajectory[timestep]['objects']
            game_w, game_h  = trajectory[timestep]['width'], trajectory[timestep]['height']

            new_state = {}

            screen_bbox = ((0, game_h), (game_w, 0))

            SIZE_DILATION = 1.0
            props = {
                'size':(
                    int(game_w * SIZE_DILATION),
                    int(game_h * SIZE_DILATION)
                ),
                'screen_bounding_box': screen_bbox,
                "height": game_h,
                "width": game_w,
            }

            for id, obj in state.items():
                if id in [0]:
                    continue
                if obj["class_id"] in ["999"]: # HACK(JP): Link this to a hyperparameters somewhere
                    continue

                x, y, w, h = obj['bounding_box']

                top_left_x = x
                top_left_y = game_h - y

                bottom_right_x = x + w
                bottom_right_y = (game_h - y) - h

                new_bbox = ((top_left_x, top_left_y), (bottom_right_x, bottom_right_y))

                c_x, c_y = obj['centroid']

                new_position = (c_x, game_h - c_y)

                new_color = hsv2rgb(kwargs["label_to_hue"][int(obj["class_id"])],1, 1)

                existence_flag = None
                if 'existence_flag' in obj:
                    existence_flag = obj['existence_flag']

                # NOTE: new attributes must be inmutable otherwise effect detector will break.
                new_obj = {
                    'id': id,
                    'class_name': obj["class_id"],
                    'name': obj["class_id"],
                    'bounding_rect': new_bbox,
                    'position': new_position,
                    'color': new_color,
                    'age': obj["age"],
                    'sprite_hash': obj['sprite_hash'],
                    # NOTE(JP): WARNING - Be careful with passing orientation value
                    # from perception. Motion breaks because movement is grounded on an
                    # object's orentation.
                    'orientation': 0.0,
                    #'shape_mask': obj["sprite_within_bounding_box"],
                    'bounding_rect_dimensions': (w, h),
                    'existence_flag': obj['existence_flag'] if 'existence_flag' in obj else None,
                    'extrapolation_step': obj['extrapolation_step'] if 'extrapolation_step' in obj else 0,
                    "walking_direction": obj["walking_direction"],
                    "direction": obj["walking_direction"],
                    "cooldown_timer":  obj["steps_since_last_moved"],
                    "moved": obj["moved"],
                    "acceleration": tuple(obj["acceleration"]),
                    "velocity": obj["mean_velocity"] * 100.0,
                    "mean_velocity": obj["mean_velocity"] * 100.0,
                    "interpretable_velocity": obj["interpretable_velocity"] * 100.0,
                    "area_anomaly": obj["area_anomaly"],
                }

                new_state[id] = new_obj

            add_EOS_objects(new_state, game_h, game_w)

            # An ordered dict is used to control the order in which objects are displayed
            # in VGDL game. The biggest object goes and the back and the smallest in the front.
            ordered_state = OrderedDict(sorted(new_state.items(), key=lambda x: x[1]["bounding_rect_dimensions"][0] * x[1]["bounding_rect_dimensions"][1], reverse=True))
            state = {
                'instances': ordered_state,
                'props': props,
                'lives': trajectory[timestep]['lives'],
                'reward': trajectory[timestep]['reward'],
                "done": trajectory[timestep]['done'],
                "num_episode": trajectory[timestep]["num_episode"],
                "timestep": timestep,
                "detected_conditions": set(detected_conditions[timestep]) if timestep in detected_conditions.keys() else set(),
                "detected_effects": set(detected_effect[timestep]) if timestep in detected_effect.keys() else set(),
                "dead_sprites": [],
                "running": True,
                "won": False,
                "lost": False,
                "ground_truth_conditions": defaultdict(set),
                "ground_truth_effects" : defaultdict(set),
                "agent_frozen": kwargs["agent_frozen"],
                "world_frozen": kwargs["world_frozen"],
            }
            action =  trajectory[timestep]['action']
            sah.append((state, action))
            calc_intertemp_properties_last_state(sah)

        return sah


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
        'name': "-1",
        'bounding_rect' : ((screen_low_x, screen_high_y+10), (screen_high_x, screen_high_y)),
        'bounding_box': (screen_low_x, screen_high_y+10, screen_w, 10),
        'position': ((screen_low_x + screen_high_x)/2, screen_high_y+5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        "moved": False,
        'color': new_color,
        "area_anomaly": False,
    }

    # bottom EOS object
    single_timestep_state[-1002] = {
        'id' : -1002,
        'class_name': "-2",
        'name': "-2",
        'bounding_rect': ((screen_low_x, screen_low_y), (screen_high_x, screen_low_y-10)),
        'bounding_box': (screen_low_x, screen_low_y, screen_w, 10),
        'position': ((screen_low_x + screen_high_x)/2, screen_low_y-5),
        'orientation': 0.0,
        'shape_mask': np.ones((10, screen_w)),
        'bounding_rect_dimensions': (screen_w, 10),
        'existence_flag': None,
        "moved": False,
        'color': new_color,
        "area_anomaly": False,
    }

    # left EOS object
    single_timestep_state[-1003] = {
        'id': -1003,
        'class_name': "-3",
        'name': "-3",
        'bounding_rect': ((screen_low_x-10, screen_high_y), (screen_low_x, screen_low_y)),
        'bounding_box': (screen_low_x-10, screen_high_y, 10, screen_h),
        'position': (screen_low_x-5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        "moved": False,
        'color': new_color,
        "area_anomaly": False,
    }

    # right EOS object
    single_timestep_state[-1004] = {
        'id': -1004,
        'class_name': "-4",
        'name': "-4",
        'bounding_rect': ((screen_high_x, screen_high_y), (screen_high_x+10, screen_low_y)),
        'bounding_box': (screen_high_x, screen_high_y, 10, screen_h),
        'position': (screen_high_x+5, (screen_low_y + screen_high_y)/2),
        'orientation': 0.0,
        'shape_mask': np.ones((screen_h, 10)),
        'bounding_rect_dimensions': (10, screen_h),
        'existence_flag': None,
        "moved": False,
        'color': new_color,
        "area_anomaly": False,
    }

    return


#####################
#                   #
#        Test       #
#                   #
#####################

"""
How to use
----------
    >>> python
"""


def main(argv):
    logging.debug("Missing test")


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
