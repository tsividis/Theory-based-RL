"""
play_curriculum_atari.py
-----
Manage curriculum game playing for atari.

----
TODO(JP): Many of the flags that are declared in declared_flags.py should be part of the
experiment's hyperparameters.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import argparse
import time
import os

# os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ["SDL_AUDIODRIVER"] = "dsp"

# Verify and change working directory.
# Working directory should be VGTranspiler.
if os.getcwd().split("/")[-1] != "VGTranspiler":
    os.chdir("VGTranspiler")

# Third party
from absl import app
from absl import flags
from absl import logging
from IPython import embed
import gym
import logging
logging.disable(logging.CRITICAL)
import numpy as np
import pygame
from tqdm import tqdm

# Local
import declare_flags
from EMPA import EMPA
from vgtranspiler.engine.game import BasicGame, graphics
from vgtranspiler.transpiler import VGDLTranspiler, parse_vgdl_file, parse_lvl_file
from vgtranspiler.lexicon import lexicon
from utils import get_useful_actions, gym_to_vgdl, vgdl_to_gym
from tests.profiling.profile import profile, log_game_score, log

FLAGS = flags.FLAGS


#####################
#                   #
#    Environment    #
#                   #
#####################

EPISODE_BUDGET = 100


class Environment(object):
    """A class that manages playing multiple episodes of a game."""

    def __init__(self, game_name):
        self.agent = None
        self.timestep_budget = FLAGS.num_timesteps
        self.episode_budget = EPISODE_BUDGET
        self.generic_burn = FLAGS.generic_burn
        self.best_score = 0
        self.accumulated_score = 0
        self.last_episode_score = 0
        self.is_carnival_win = False

        self.env = gym.make("{}NoFrameskip-v4".format(game_name))
        self.set_seed(FLAGS.seed)

    def get_vgdl_available_actions(self):
        """Get game's actions space in VGDL vocabulary."""
        gym_available_actions = get_useful_actions(self.env)
        vgdl_available_actions = gym_to_vgdl(gym_available_actions, self.env)
        return vgdl_available_actions

    def set_agent(self, agent):
        self.agent = agent

    def set_seed(self, seed):
        np.random.seed(seed)
        self.env.seed(seed)

    @profile(sort_by="cumulative", strip_dirs=True, tmp_path=True)
    def play_curriculum(self):
        """Run episodes until game is won or we are out of timestep or episode budget."""
        win = False
        episode = 0
        experiment_timestep = 0
        remaining_timestep_budget = self.timestep_budget - experiment_timestep

        while True:
            logging.info("%" * 50)
            logging.info(" " * 20 + "EPISODE {}".format(episode))
            logging.info("%" * 50)

            done, timesteps_in_experiment = self.run_episode(
                remaining_timestep_budget, episode, experiment_timestep
            )

            episode += 1
            experiment_timestep += timesteps_in_experiment
            remaining_timestep_budget = self.timestep_budget - experiment_timestep


            logging.info(
                "Finished episode {}: {} timesteps".format(
                    episode, timesteps_in_experiment
                )
            )

            if self.timestep_budget <= experiment_timestep:
                logging.info(
                    "[DONE] Experiment finished: Out of timestep budget: {} processed".format(
                        experiment_timestep
                    )
                )
                break
            if self.episode_budget <= episode:
                logging.info(
                    "[DONE] Experiment finished: Out of episode budget: {} processed".format(
                        episode
                    )
                )
                break

        self.env.close()
        logging.info("%" * 50)
        logging.info(" " * 20 + "END OF EXPERIMENT")
        logging.info("%" * 50)
        log("END OF EXPERIMENT")

    def run_episode(self, timestep_budget, episode, experiment_timestep):
        """Run atari episode."""
        log("EPISODE {}".format(episode))

        info = {}
        reward = 0
        episode_score = self.last_episode_score if self.is_carnival_win else 0
        done = False
        ale = self.env.env.ale
        ram = ale.getRAM()
        observation = self.env.reset()

        # if episode == 0:
        #     run_generic_burn(self.generic_burn, self.env, self.agent)

        self.is_carnival_win, rewards = False, []
        for timestep in range(timestep_budget):

            # Generic burn
            if episode == 0 and timestep < self.generic_burn:
                action = self.agent.get_random_action()
                gym_action = vgdl_to_gym([action], self.env)[0]
                logging.info("{}/{}: action: {}".format(timestep, self.generic_burn, action))
            else:
                action = self.agent.get_next_action(observation, reward, done, info, ram)
                gym_action = vgdl_to_gym([action], self.env)[0]
                logging.info("{}/{}: action: {}".format(timestep, timestep_budget, action))

            # If we are done then take another step in the environment
            if done:
                break

            observation, reward, done, info = self.env.step(gym_action)
            save_raw_frame(self.env, experiment_timestep + timestep)

            rewards.append(reward)
            if (FLAGS.game_name == "Carnival"):
                steps_with_points_in_last_10_steps = 0
                for rew in rewards[::-1][:10]:
                    if rew > 0:
                        steps_with_points_in_last_10_steps += 1

                if steps_with_points_in_last_10_steps >= 2:
                    self.is_carnival_win = True

            if (FLAGS.game_name == "Pong" and reward > 0) or (FLAGS.game_name != "Pong"):
                episode_score += reward

            self.accumulated_score += reward
            self.best_score = max(self.best_score, episode_score)

            if (experiment_timestep + timestep) % 60 == 0 or done:
                log_game_score(
                    experiment_timestep + timestep,
                    episode,
                    episode_score,
                    timestep,
                    self.best_score,
                    self.accumulated_score,
                )

            ram = ale.getRAM()
            logging.info("{}/{}: action: {}".format(timestep, timestep_budget, action))
            log("action {}".format(timestep))

        self.last_episode_score = episode_score

        log("EPISODE SCORE: {}".format(self.accumulated_score))
        log("END OF EPISODE")
        log("\n\n\n")

        return done, timestep + 1


#####################
#                   #
#     Functions     #
#                   #
#####################


def run_generic_burn(timestep_budget, env, agent):
    """Run generic burn once at the beginning of the first episode."""
    if timestep_budget == 0:
        return

    logging.info("-" * 25)
    logging.info(" " * 6 + "Generic Burn")
    logging.info("-" * 25)

    for timestep in range(timestep_budget):
        action = agent.get_random_action()
        gym_action = vgdl_to_gym([action], env)[0]
        _, _, _, _ = env.step(gym_action)
        logging.info("{}/{}: action: {}".format(timestep, timestep_budget, action))

    logging.info("-" * 25)
    print


def create_experiment_directory():
    outpath = "experiments/{}/{}/{}/{}/".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
    )
    if not os.path.exists(outpath):
        os.makedirs(outpath)

def create_raw_frames_directory():
    outpath = "experiments/{}/{}/{}/{}/raw_frames/".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
    )
    if not os.path.exists(outpath):
        os.makedirs(outpath)

def save_raw_frame(env, timestep):
    outpath = "experiments/{}/{}/{}/{}/raw_frames".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
    )
    env.env.ale.saveScreenPNG('{}/timestep_{}.png'.format(outpath, timestep))

#####################
#                   #
#       Main        #
#                   #
#####################


def main(argv):

    # Start experiment
    # -----
    create_experiment_directory()
    create_raw_frames_directory()

    hyperparameter_idxs = {
        "experiment_params": FLAGS.experiment_params_idx,
        "perception_params": FLAGS.perception_params_idx,
        "heuristic_params": FLAGS.heuristic_params_idx,
        "heuristic_weights": FLAGS.heuristic_weights_idx,
        "metacontroller_params": FLAGS.metacontroller_params_idx,
        "consistency_params": FLAGS.consistency_params_idx,
        "property_detector_params": FLAGS.property_detector_params_idx,
        "model_learner_params": FLAGS.model_learner_params_idx,
        "object_parser_params": FLAGS.object_parser_params_idx,
        "interpolation_params": FLAGS.interpolation_params_idx,
        "state_action_history_params": FLAGS.state_action_history_params_idx,
        "metaperception_params": FLAGS.metaperception_params_idx,
    }

    # init environment
    # -----
    environment = Environment(FLAGS.game_name)

    # init agent
    # -----
    empa = EMPA(
        hyperparameter_idxs=hyperparameter_idxs,
        AVAILABLE_ACTIONS=environment.get_vgdl_available_actions(),
    )

    # add agent to environment
    # -----
    environment.set_agent(empa)

    # run curriculum
    # -----
    environment.play_curriculum()


if __name__ == "__main__":
    # logging.set_verbosity(logging.DEBUG)
    app.run(main)
