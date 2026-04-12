"""
This capsule allows the full EMPA2 agent to be run on a specified game,
and produces a video of the agent's game-play.

### RUNNING THE AGENT
---
Editing the command string in the 'run' file in /code allows the user to specify the following options:

    python run.py --_game_name='Pong' --_timesteps=30000 --_seed=0 --_tag='demo_v1'

Parameters that can be specified.

    --_game_name [str]: Selects which game to run.
        Options: Breakout, Pong, Carnival, SpaceInvaders and Freeway.
    --_tag [str]: Tag for the experiment.
        Example: demo_v1, demo_v2, etc.
    --_seed [int]: Seed for the random number generator.
    --_timesteps [int]: Number of timesteps to run the agent for.


### EXPERIMENT OUTPUT:
---

[NOTE]: Most games take a long time to run -- runs range from a few minutes to 24 - 72 hours.


To aid in review, we have prepared demo versions of each game. [TODO] ( "demo_mini_aliens", "demo_mini_bait", "demo_mini_butterflies", and "demo_mini_zelda"), featuring only two levels of each game and smaller, simpler game boards on each level.

While the demo runs, it will produce printouts of when the agent is planning or acting, as well as whether an episode has been won or lost.

Add instructions on where to fin the logs for the experiment that just ran.

    > PATH = "../VGTranspiler/experiments/atari/{game_name}/yyyy.mm.dd/{experiment_id}/{all_experiment_files}"

Relevant experiment files:

    - config.txt
    - [DEBUG] imgs_movie_{experiment_id}.avi
    - [TODO] original_movie_{experiment_id}.avi
    - gamelog_{experiment_id}.log
    - game_score_{experiment_id}.csv


"""


#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import os
import time
from datetime import datetime

# Third party
from absl import app
from absl import flags
from absl import logging
FLAGS = flags.FLAGS


# Declare flags
# -----
flags.DEFINE_string("_game_name", "Pong", "Name of game executed.")
flags.DEFINE_integer("_timesteps", 30000, "Number of timesteps to run agent.")
flags.DEFINE_string("_tag", "demo_v1", "Tag for identification of experiment.")
flags.DEFINE_integer("_seed", 1, "Experiment seed.")
flags.DEFINE_boolean("make_movie", "False", "Indicate whether to make movie from plan.")

#####################
#                   #
#    functions      #
#                   #
#####################

def assert_game_name():
    # Make sure correct game name is specified.
    # -----
    if FLAGS._game_name in ['Breakout', 'Carnival', 'SpaceInvaders', 'Pong', 'Freeway']:
        pass
    else:
        logging.error(
            """
            Game name not recognized. Please select from the following:
            Breakout, Carnival, SpaceInvaders, Pong, Freeway.
            """
        )
        raise NotImplementedError


def run_empa():
    """
    Run the EMPA agent.
    """

    EXPERIMENT_ID = generate_experiment_id()
    EXPERIMENT_DIRECTORY_OUTPATH = generate_experiment_outpath(EXPERIMENT_ID)
    LOG_FILEPATH = EXPERIMENT_DIRECTORY_OUTPATH + "gamelog_{}.log".format(EXPERIMENT_ID)

    # Run
    # -----
    os.system(
        """
        python -m play_atari_curriculum --game_name={} --num_timesteps={} --experiment_id={} --tag={} --seed={} --experiment_outpath {} --make_movie={}
        """.format(
            FLAGS._game_name,
            FLAGS._timesteps,
            EXPERIMENT_ID,
            FLAGS._tag,
            FLAGS._seed,
            EXPERIMENT_DIRECTORY_OUTPATH,
            FLAGS.make_movie,
            # LOG_FILEPATH
        )
    )


def generate_experiment_id():
    return "{}_{}_seed-{}_tag-{}".format(
        time.strftime('%Y.%m.%d_%H.%M.%S'),
        FLAGS._game_name,
        FLAGS._seed,
        FLAGS._tag
    )


def generate_experiment_outpath(EXPERIMENT_ID):
    date = time.strftime("%Y.%m.%d")
    experiment_outpath = "experiments/{}/{}/{}/{}/".format(
        "atari", FLAGS._game_name, date, EXPERIMENT_ID
    )
    if not os.path.exists(experiment_outpath):
        os.makedirs(experiment_outpath)
    return experiment_outpath


#####################
#                   #
#        Main       #
#                   #
#####################

def main(argv):
    # Make sure correct game name is specified.
    assert_game_name()
    # Run EMPA
    run_empa()

if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
