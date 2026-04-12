"""
inference_engine.py
-----
Contains wrapper for inference module.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third Party
from absl import app
from absl import flags
from absl import logging
import cPickle as pickle
from IPython import embed
from tqdm import tqdm
from pprint import pprint
# Local
from perception.utils import collect_video, str2bool
from inference.inference_engine import InferenceEngine
# from inference.test.sah import
from inference.test.base_theory import game_desc, static_state, dynamic_state
from inference.theory import Theory
FLAGS = flags.FLAGS
from vgengine.systems import control
import pandas as pd

#####################
#                   #
#     Constants     #
#                   #
#####################

vgdl_to_gym = {
    None: 'NONE',
    control.Keyboard.K_UP: 'UP',
    control.Keyboard.K_DOWN: 'DOWN',
    control.Keyboard.K_LEFT: 'LEFT',
    control.Keyboard.K_RIGHT: 'RIGHT',
    control.Keyboard.K_SPACE: 'FIRE',
}

#####################
#                   #
#       Test        #
#                   #
#####################

def main(argv):

    theory = Theory(base_desc_filename="examples/blank/blank.vgdl")
    theory.game_desc = game_desc
    theory._scene = None
    scene = theory.scene
    # scene.set_state(static_state, planner_state=False, create_mode=True)
    scene.set_state(dynamic_state, planner_state=False, create_mode=True)

    """
    Test output is only valid for left motion and None.
    """
    action_sequence = [
        None,
        None,
        None,
        276,
        276,
        276,
        None,
        None,
        None,
        276,
        276,
        None,
        None,
        276,
        276,
    ]

    # action_sequence = [
    #     None,
    #     276,
    #     276,
    #     276,
    #     276,
    #     276,
    # ]

    # action_sequence = [
    #     None,
    #     None,
    #     None,
    #     None,
    #     None,
    #     None,
    # ]
    from copy import deepcopy
    records = []
    for index, action in enumerate(action_sequence):
        init_velocity = deepcopy(scene._id2instance[14].velocity),
        scene.step(action)
        obs = {
            "class": "paddle",
            "mass": scene._id2instance[14].body.mass,
            "last_action": vgdl_to_gym[action],
            "impulse": theory.game_desc["descriptions"]["action_sets"][0]["mappings"][0]["actions"][0]["params"] if action else "-",
            "position": scene._id2instance[14].position,
            "init_velocity": init_velocity,
            "end_velocity": scene._id2instance[14].velocity,
        }
        records.append(obs)
    logging.info(records)

    order = [
    'class',
    'mass',
    'last_action',
    'impulse',
    'init_velocity',
    'end_velocity',
    'position',]

    df = pd.DataFrame.from_records(records,columns=order)
    df.to_csv("inference/test/output.csv")
    embed()





if __name__ == "__main__":
    flags.DEFINE_string("game_name", "Breakout", "Name of game executed.")
    flags.DEFINE_list(
        "class_ids",
        [],
        "Subset of classes for which to run controller search (eventually inference) name of classes executed.",
    )
    flags.DEFINE_integer(
        "num_timesteps", 50, "Number of timesteps to take in recorded trajectory.",
    )
    flags.DEFINE_integer(
        "class_burn",
        25,
        "Number of timesteps of burn-in for class information collection.",
        short_name="cb",
    )
    flags.DEFINE_integer(
        "generic_burn", 0, "Number of timesteps of generic burn-in.", short_name="gb",
    )
    flags.DEFINE_boolean(
        "mean_cooldown",
        True,
        "True if we want to take mean cooldown value for Walker controllers. False if we require search over all observed cooldowns",
    )
    flags.DEFINE_list("record_windows", [], "window numbers in sah to record")

    # DISPLAY Flags
    # ----
    flags.DEFINE_string("game", "inference_engine", "Name of game executed.")
    flags.DEFINE_boolean(
        "make_movie", False, "Indicate whether to make movie from plan."
    )

    flags.DEFINE_list(
        "resolution", ["640", "480"], "Screen Resolution.", short_name="s"
    )
    flags.DEFINE_integer("framerate", 60, "Framerate (FPS).", short_name="t")

    flags.DEFINE_integer(
        "record", None, "Record the first [] timesteps", short_name="m"
    )
    flags.DEFINE_boolean(
        "fullscreen", False, "Set display mode to full screen.", short_name="f"
    )
    flags.DEFINE_boolean("doublebuf", False, "Allow double buffering.", short_name="d")
    flags.DEFINE_boolean(
        "hwsurface", False, "Use hardware surface, only in fullscreen.", short_name="x"
    )
    flags.DEFINE_boolean("opengl", False, "Use OpenGL.", short_name="o")
    flags.DEFINE_boolean("resizable", False, "Make window resizable.", short_name="r")
    flags.DEFINE_boolean(
        "noframe", False, "Display window will have no border.", short_name="n"
    )

    flags.DEFINE_boolean("headless", False, "Run the engine without a screen.")
    flags.DEFINE_boolean("debug", False, "Enable debugger tools.")
    flags.DEFINE_boolean(
        "AppleMagnifiedMode", None, "Boost perfomance on retina displays."
    )

if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
