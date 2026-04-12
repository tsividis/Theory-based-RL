
#####################
#                   #
#      IMPORTs      #
#                   #
#####################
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
flags.DEFINE_string("name", None, "Name of game executed.")
flags.DEFINE_string("_env", "atari", "Environment name.")
flags.DEFINE_string("_tag", "None", "Tag for identification.")
flags.DEFINE_integer("_seed", 0, "Experiment seed.")
flags.DEFINE_integer("game_height", 512, "Game screen height (Atari default).")
flags.DEFINE_integer("game_width", 512, "Game screen width (Atari default).")
flags.DEFINE_boolean("_ram", True, "True to use decoded RAM state. False, otherwise.")

#####################
#                   #
#        Main       #
#                   #
#####################

def main(argv):

    # Config
    # -----
    if FLAGS.name in ['Carnival', "c"]:
        game_name = 'Carnival'
        num_timesteps = 60000
        class_burn = 25
        generic_burn = 125
        action_burn = 200
        load_theory = False

    elif FLAGS.name in ['SpaceInvaders', "s"]:
        game_name = 'SpaceInvaders'
        num_timesteps = 60000
        class_burn = 25
        generic_burn = 125
        action_burn = 200
        load_theory = False

    elif FLAGS.name in ['Pong', "p"]:
        game_name = 'Pong'
        num_timesteps = 60000
        class_burn = 25
        generic_burn = 125
        action_burn = 200
        load_theory = False

    elif FLAGS.name in ['Breakout', "b"]:
        game_name = 'Breakout'
        num_timesteps = 60000
        class_burn = 25
        generic_burn = 125
        action_burn = 200
        load_theory = False

    elif FLAGS.name in ['Freeway', "f"]:
        game_name = 'Freeway'
        num_timesteps = 60000
        class_burn = 25
        generic_burn = 125
        action_burn = 200
        load_theory = False

    elif FLAGS.name in ['DemonAttack', "d"]:
        game_name = 'DemonAttack'
        num_timesteps = 5000
        class_burn = 25
        generic_burn = 0
        action_burn = 500
        load_theory = False

    elif FLAGS.name in ['Asterix', "ax"]:
        game_name = 'Asterix'
        num_timesteps = 5000
        class_burn = 25
        generic_burn = 0
        action_burn = 500
        load_theory = False

    elif FLAGS.name in ['MsPacman', "m"]:
        game_name = 'MsPacman'
        num_timesteps = 300
        class_burn = 25
        generic_burn = 0
        action_burn = 500
        load_theory = False

    elif FLAGS.name in ['Alien', "a"]:
        game_name = 'Alien'
        num_timesteps = 300
        class_burn = 25
        generic_burn = 0
        action_burn = 500
        load_theory = False

    else:
        raise NotImplementedError

    # Log
    # -----
    date = time.strftime("%Y.%m.%d")
    experiment_id = "{}_{}_seed-{}_tag-{}".format(
        time.strftime('%Y.%m.%d_%H.%M.%S'),
        game_name,
        FLAGS._seed,
        FLAGS._tag
    )
    filename = "gamelog_{}.log".format(experiment_id)
    experiment_outpath = "experiments/{}/{}/{}/{}/".format(FLAGS._env, game_name, date, experiment_id)
    if not os.path.exists(experiment_outpath):
        os.makedirs(experiment_outpath)
    file_outpath = experiment_outpath + filename


    # Run in terminal
    # -----

    # os.system(
    #     """
    #     python -m play_atari_curriculum --game_name={} --num_timesteps={} --ram={} --class_burn={} --generic_burn={} --action_burn={} --load_theory={} --experiment_id={} --tag {} --seed {} --experiment_outpath {} --debug
    #     """.format(
    #         game_name,
    #         num_timesteps,
    #         FLAGS._ram,
    #         class_burn,
    #         generic_burn,
    #         action_burn,
    #         load_theory,
    #         experiment_id,
    #         FLAGS._tag,
    #         FLAGS._seed,
    #         experiment_outpath,
    #         # file_outpath
    #     )
    # )

    # Run with log
    # -----
    os.system(
        """
        python -m play_atari_curriculum --game_name={} --num_timesteps={} --ram={} --class_burn={} --generic_burn={} --action_burn={} --load_theory={} --experiment_id={} --tag {} --seed {} --experiment_outpath {} --debug > {} 2>&1
        """.format(
            game_name,
            num_timesteps,
            FLAGS._ram,
            class_burn,
            generic_burn,
            action_burn,
            load_theory,
            experiment_id,
            FLAGS._tag,
            FLAGS._seed,
            experiment_outpath,
            file_outpath
        )
    )

if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
