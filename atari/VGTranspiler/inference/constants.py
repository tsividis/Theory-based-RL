"""
constants.py
-----
Constants used in controller_search.py
"""

# Local
from controller_search_structures import (
    Action,
    ActionSet,
    Controller,
    Mapping,
    VelocityParam,
    ForceParam,
    PressType,
    ListPARAM,
    LRUDParam,
    LRParam,
    UDParam,
    DiscreetRange,
    DiscreetSweep,
    Constant,
    MoveAction,
)
from vgengine.systems import control

# Library can be commented as need be for experiments.
KEY_CODES = {
    'LEFT': control.Keyboard.K_LEFT,
    'RIGHT': control.Keyboard.K_RIGHT,
    'UP': control.Keyboard.K_UP,
    'DOWN': control.Keyboard.K_DOWN,
    'SPACE': control.Keyboard.K_SPACE,
    'NONE': None
}

PRESS_TYPE_CODES={
    0: "START",
    1: "WHILE",
    2: "END",
}

# Translate VGEngine keys to VGDL keys and back.
CODE_TRANSLATE = {
    control.Keyboard.K_LEFT: "LEFT",
    control.Keyboard.K_RIGHT: "RIGHT",
    control.Keyboard.K_UP: "UP",
    control.Keyboard.K_DOWN: "DOWN",
    control.Keyboard.K_SPACE: "SPACE",
}

"""
NOTE: We order the controllers in CONTROLLER_LIBRARY in increasing order of simplicity to select
the simplest controller in cases where errors for more than one controller are the same
For example: None is place above Walker since Walker can compete with None to give no movement.
But we desire None in such a case.
"""
CONTROLLER_LIBRARY = [
    # Controller("Timer", action_sets=["None"]),

    Controller(None, action_sets=["None"]),
    Controller(
        "Walker",
        params=[LRParam(), DiscreetRange(1,5,1)],
        action_sets=[
            # "LR_K",
            "LR_KV",
            # "LR_C",
            # "LR_CV"
        ]
    ),

    Controller(
        "Walker",
        params=[UDParam(), DiscreetRange(1,5,1)],
        action_sets=[
            # "UD_K",
            "UD_KV",
            # "UD_C"
        ]
    ),

    Controller(
        "Keyboard",
        action_sets=[
            # NO SHOOT
            # "LR_KV",
            # "UD_KV",
            # 'UD_CV',
            # 'LR_CV',

            # not in use
            # "LR_K",
            # "UD_K",
            # "LR_C",
            # "UD_C",

            # SHOOT
            "LRS_KV",
            "UDS_KV",
            # 'UDS_CV',
            # 'LRS_CV',

            # not in use
            # "LRS_K",
            # "UDS_K",
            # "LRS_C",
            # "UDS_C",

            # 'UDS_C',  # NOhyperTE: Continuous motion
            # 'LRS_C',  # NOTE: Continuous motion

            # "LRUD_K",
            # "LRUDS_K",  # NOTE(JP): includes shoot map
        ]
    ),

    Controller(
        "DampingKeyboard",
        action_sets=[
            # NOTE: Action sets must be continuous motion for this to work.
            # 'UDS_CV',  # NOTE: Continuous motion
            # 'LRS_CV',  # NOTE: Continuous motion
            # Apply Impulse.
            'UDS_C',  # NOTE: Continuous motion
            'LRS_C',  # NOTE: Continuous motion
        ]
    ),


    Controller(
        "DampingAlternatingKeyboard",
        action_sets=[
            # NOTE: Action sets must be continuous motion for this to work.
            # 'UDS_CV',  # NOTE: Continuous motion
            # 'LRS_CV',  # NOTE: Continuous motion
            # Apply Impulse.
            'UDS_C',  # NOTE: Continuous motion
            'LRS_C',  # NOTE: Continuous motion
        ]
    ),

    # Controller(
    #     "DampingCooldownKeyboard",
    #     action_sets=[
    #         # NOTE: Action sets must be continuous motion for this to work.
    #         # 'UDS_CV',  # NOTE: Continuous motion
    #         # 'LRS_CV',  # NOTE: Continuous motion
    #         # Apply Impulse.
    #         'UDS_C',  # NOTE: Continuous motion
    #         'LRS_C',  # NOTE: Continuous motion
    #     ]
    # ),


    Controller(
        "CooldownKeyboard",
        action_sets=[
            "LRS_KV",
            "UDS_KV",
            # NOTE(JP): Are these actually needed?
            # 'UDS_CV',
            # 'LRS_CV',
        ]
    ),

    # TODO(JP)
    # Controller("ChaserController", params=[ClassParam()]),
    # Controller("Random", params=[DiscreetParam([0.1])]),
]

BULLET_CONTROLLER_LIBRARY = [
    Controller(
        "Walker",
        params=[LRParam(), DiscreetRange(1,5,1)],
        action_sets=[
            # "LR_K",
            "LR_KV",
            # "LR_C"
        ]
    ),
    Controller(
        "Walker",
        params=[UDParam(), DiscreetRange(1,5,1)],
        action_sets=[
            # "UD_K",
            "UD_KV",
            # "UD_C"
        ]
    ),
]

"""
NOTE:
Action sets shouldn't contain two Mappings for the same key eventhough the type of
action is different. We might want to rethink this. For the momentthe type of
action (different from 'Move') should be expressed as a parameter in ActionSet.
For example, continuous_motion param is used to identify whether the action set
should contain a set SetVelocity to zero mapping.

Naming strategy
-----
An action set name represents the key maps that it suppports as well as configuration
details. i.e. Shooting and Continuous Motion.

    L: LEFT
    R: RIGHT
    U: UP
    D: DOWN
    S: SHOOT
    K: Discrete motion; Stops after releasing key. (e.g. SpaceInvaders)
    C: CONTINUOUS MOTION (e.g. breakout)
    V: USE SetVelocity instead of ApplyImpulse

"""

#TODO(JP): Add shooting param to action sets with continuous_motion.
ACTION_SET_LIBRARY = {
    # NOTE: Setting continuous movement to True so that the velocity is not set to zero for this objects.
    "None": ActionSet([], continuous_motion=True),
    "S_C": ActionSet([], continuous_motion=True, shoot=True),
    "LR_C": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
        ],
        continuous_motion=True
    ),
    "UD_C": ActionSet(
        [
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        continuous_motion=True
    ),
    "LRS_C": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
        ],
        continuous_motion=True,
        shoot=True
    ),
    "UDS_C":ActionSet(
        [
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        continuous_motion=True,
        shoot=True
    ),
    "LRUD_C": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        continuous_motion=True
    ),

    "LRUDS_C": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        continuous_motion=True,
        shoot=True
    ),

    "LR_K": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
        ]
    ),
    "UD_K": ActionSet(
        [
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ]
    ),
    "LR_KV": ActionSet(
        [
            Mapping("LEFT", Action("SetVelocity", params=[VelocityParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("SetVelocity", params=[VelocityParam(sign=1), Constant(0)])),
        ]
    ),
    "UD_KV": ActionSet(
        [
            Mapping("UP", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("DOWN", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ]
    ),
    "LRS_KV": ActionSet(
        [
            Mapping("LEFT", Action("SetVelocity", params=[VelocityParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("SetVelocity", params=[VelocityParam(sign=1), Constant(0)])),
        ],
        shoot=True,
    ),
    "UDS_KV": ActionSet(
        [
            Mapping("UP", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("DOWN", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ],
        shoot=True,
    ),
    "UD_CV": ActionSet(
        [
            Mapping("UP", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("DOWN", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ],
        continuous_motion=True
    ),
    "UDS_CV": ActionSet(
        [
            Mapping("UP", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("DOWN", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ],
        continuous_motion=True,
        shoot=True,
    ),
    "LR_CV": ActionSet(
        [
            Mapping("LEFT", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("RIGHT", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ],
        continuous_motion=True
    ),
    "LRS_CV": ActionSet(
        [
            Mapping("LEFT", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=-1)])),
            Mapping("RIGHT", Action("SetVelocity", params=[Constant(0), VelocityParam(sign=1)])),
        ],
        continuous_motion=True,
        shoot=True,
    ),
    "LRS_K": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
        ],
        shoot=True
    ),
    "UDS_K": ActionSet(
        [
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        shoot=True
    ),
    "LRUD_K": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ]
    ),
    "LRUDS_K": ActionSet(
        [
            Mapping("LEFT", Action("ApplyImpulse", params=[ForceParam(sign=-1), Constant(0)])),
            Mapping("RIGHT", Action("ApplyImpulse", params=[ForceParam(sign=1), Constant(0)])),
            Mapping("UP", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=-1)])),
            Mapping("DOWN", Action("ApplyImpulse", params=[Constant(0), ForceParam(sign=1)])),
        ],
        shoot=True
    ),
}
