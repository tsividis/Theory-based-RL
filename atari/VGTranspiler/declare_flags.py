"""
declare_flags.py
-----
Manage curriculum game playing for atari.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import time

# Third party
from absl import app
from absl import flags
from absl import logging


# GENERAL PURPOSE
# -----
flags.DEFINE_integer("seed", 0, "Experiment's seed.")
flags.DEFINE_string("env", "atari", "Name of environment (atari or moog).")
flags.DEFINE_string("game", "Carnival", "Name of game executed.")
flags.DEFINE_string("game_name", "Carnival", "Name of game executed.")
flags.DEFINE_boolean("ram", True, "True to use decoded RAM state. False, otherwise.")
flags.DEFINE_boolean("make_movie", False, "Indicate whether to make movie from plan."
)
flags.DEFINE_string(
    "experiment_id",
    time.strftime("%Y%m%d_%H%M%S") + str(time.time())[-2:],
    "ID for the current experiment."
)
flags.DEFINE_string(
    "date", time.strftime("%Y.%m.%d") , "Current date."
)
flags.DEFINE_string(
    "tag", "None", "Tag for identification."
)
flags.DEFINE_string(
    "experiment_outpath",
    "experiments/",
    "The path to the experiment's output directory."
)

# HYPERPARAMETERS
# -----
flags.DEFINE_integer("experiment_params_idx", 0, "Index for experiment params hyperparameters")
flags.DEFINE_integer("perception_params_idx", 0, "Index for perception params hyperparameters")
flags.DEFINE_integer("heuristic_params_idx", 0, "Index for heuristic params hyperparameters")
flags.DEFINE_integer("heuristic_weights_idx", 0, "Index for heuristic weights hyperparameters")
flags.DEFINE_integer("metacontroller_params_idx", 0, "Index for metacontroller params hyperparameters")
flags.DEFINE_integer("consistency_params_idx", 0, "Index for consistency params hyperparameters")
flags.DEFINE_integer("property_detector_params_idx", 0, "Index for property detector params hyperparameters")
flags.DEFINE_integer("model_learner_params_idx", 0, "Index for model learner params hyperparameters")
flags.DEFINE_integer("object_parser_params_idx", 0, "Index for object parser params hyperparameters")
flags.DEFINE_integer("interpolation_params_idx", 0, "Index for interpolation params hyperparameters")
flags.DEFINE_integer("state_action_history_params_idx", 0, "Index for SAH params hyperparameters")
flags.DEFINE_integer("metaperception_params_idx", 0, "parameters")

# PYGAME - (ATARI)
# -----
flags.DEFINE_list(
    "resolution", ["480", "640 "], "Screen Resolution.", short_name="s"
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

# MOOG
# -----
flags.DEFINE_string(
    "sockfilepath",
    "unix:///tmp/gym-socket",
    "A unique filepath where the Unix domain server will bind."
)

# PERCEPTION
# -----
flags.DEFINE_boolean("cache", False, "(dev-only) Should we use perception cache?")

flags.DEFINE_integer(
    "num_timesteps", 30000, "Number of timesteps to take in recorded trajectory.",
)
flags.DEFINE_integer(
    "action_burn",
    200,
    "Number of timesteps that EMPA will take random actions",
    short_name="ab",
)
flags.DEFINE_integer(
    "generic_burn", 125, "Number of timesteps of generic burn-in.", short_name="gb",
)
flags.DEFINE_integer(
    "class_burn",
    25,
    "Number of timesteps of burn-in for class information collection.",
    short_name="cb",
)
# INFERENCE
# -----
flags.DEFINE_list(
    "class_ids",
    [],
    "Subset of classes for which to run controller search (eventually inference) name of classes executed.",
)
flags.DEFINE_list("record_windows", [], "window numbers in sah to record")
flags.DEFINE_boolean("load_theory", False, "Load hard coded theory.")

# TESTING
# -----