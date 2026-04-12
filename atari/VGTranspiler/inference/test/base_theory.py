import numpy as np
from absl import app
from absl import flags
from absl import logging
FLAGS = flags.FLAGS

#####################
#                   #
#     Constants     #
#                   #
#####################

# Mapping
MASS = 1
DISPLACEMENT = 5
IMPULSE = 700

# Initial state
INITIAL_VELOCITY = 2

# Constants
SIGN = -1
CONSTANT = 100

#####################
#                   #
#       THEORY      #
#                   #
#####################

game_desc = {
    "descriptions": {
        "action_sets": [
            {
                "mappings": [
                    {
                        "actions": [{"name": "Move", "params": [
                            # SIGN * IMPULSE,
                            DISPLACEMENT*MASS*CONSTANT*SIGN,
                            0.0
                        ]}],
                        "inputs": ["LEFT"],
                        "press_type": 0,
                    },
                    {
                        "actions": [{"name": "SetVelocity", "params": [0, 0]}],
                        "inputs": ["LEFT"],
                        "press_type": 2,
                    },
                    {
                        "actions": [{"name": "Move", "params": [100.0, 0.0]}],
                        "inputs": ["RIGHT"],
                        "press_type": 0,
                    },
                    {
                        "actions": [{"name": "SetVelocity", "params": [0, 0]}],
                        "inputs": ["RIGHT"],
                        "press_type": 2,
                    },
                    {
                        "actions": [{"name": "SetVelocity", "params": [0, 0]}],
                        "inputs": ["SPACE"],
                        "press_type": 0,
                    },
                ],
                "name": "902ba3cda1883801594b6e1b452790cc53948fda",
            },
        ],
        "classes": [
            {
                "children": [],
                "name": "7",
                "props": {
                    "actionset": {
                        "name": "902ba3cda1883801594b6e1b452790cc53948fda",
                        "params": [],
                    },
                    "body": {"name": "Dynamic", "params": []},
                    "color": (1.0, 0.16470588235294117, 0.0),
                    "controller": {"name": "Keyboard", "params": []},
                    "mask": 15,
                    "mass": MASS,
                    "shape": {"name": "Rect", "params": [16, 4]},
                    "sprite": {"name": "Rect", "params": [16, 4]},
                },
            },
        ],
        "groups": [],
        "rules": [],
        "termination_rules": [],
    },
    "props": {"game_type": "BasicGame", "name": "Blank"},
}

#####################
#                   #
#  initial States   #
#                   #
#####################
"""
Initial states for the scene.
"""

static_state = {
    "instances":{
        14: {
            'acceleration': (0.0, 0.0),
            'age': 0,
            'back_acceleration': (0.0, 0.0),
            'back_velocity': (0.0, 0.0),
            'bounding_rect': ((117, 20), (133, 16)),
            'bounding_rect_dimensions': (16, 4),
            'class_name': '7',
            'color': (255, 42, 0),
            'cooldown_timer': 0,
            'direction': 'RIGHT',
            'existence_flag': None,
            'forward_acceleration': (0.0, 0.0),
            'forward_velocity': (0.0, 0.0),
            'id': 14,
            'name': '7',
            'orientation': 0,
            'position': (0.0, 0.0),
            'shape_mask': np.array([[255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.]], dtype=np.float32),
            'velocity': np.array([0.,    0.]),
            'walking_direction': 'RIGHT'
            },
    },
    'lives': {'ale.lives': 5},
    # HACK(GENERAL: Hard coding - Screen size - JP Please review)
    'props': {'screen_bounding_box': ((0, FLAGS.game_height), (FLAGS.game_width, 0)), 'size': (FLAGS.game_width * 3, FLAGS.game_height * 3)},
    'timestep': 0
}

dynamic_state = {
    "instances":{
        14: {
            'acceleration': (1.0, 0.0),
            'age': 0,
            'back_acceleration': (1.0, 0.0),
            'back_velocity': (1.0, 0.0),
            'bounding_rect': ((117, 20), (133, 16)),
            'bounding_rect_dimensions': (16, 4),
            'class_name': '7',
            'color': (255, 42, 0),
            'cooldown_timer': 0,
            'direction': 'RIGHT',
            'existence_flag': None,
            'forward_acceleration': (1.0, 0.0),
            'forward_velocity': (1.0, 0.0),
            'id': 14,
            'name': '7',
            'orientation': 0,
            'position': (0.0, 0.0),
            'shape_mask': np.array([[255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.],
                    [255., 255., 255., 255., 255., 255., 255., 255., 255., 255., 255.,
                    255., 255., 255., 255., 255.]], dtype=np.float32),
            'velocity': np.array([SIGN * INITIAL_VELOCITY * CONSTANT,    0.]),
            'walking_direction': 'RIGHT'
            },
    },
    'lives': {'ale.lives': 5},
    # HACK(GENERAL: Hard coding - Screen size)
    'props': {'screen_bounding_box': ((0, FLAGS.game_height), (FLAGS.game_width, 0)), 'size': (FLAGS.game_width * 3, FLAGS.game_height * 3)},
    'timestep': 0
}