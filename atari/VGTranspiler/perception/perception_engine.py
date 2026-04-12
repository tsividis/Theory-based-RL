"""
perception_engine.py
-----
Contains wrapper for perception modules: Object Tracking and Object Classification.

-----
TODO: Missing implementation of perception cache that was useful for faster debugging.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import os
import sys

sys.path.append("/Users/j/repos/tbrl/VGTranspiler")

# Third Party
from absl import app
from absl import flags
from absl import logging
import cPickle as pickle
import cv2
from IPython import embed
import gym
from tqdm import tqdm

# Local
from make_movie import create_movie_from_files
from decoders_atari.decoders.breakout_decoder import BreakoutDecoder
from decoders_atari.decoders.pong_decoder import PongDecoder
from decoders_atari.decoders.space_invaders_decoder import SpaceInvadersDecoder
from decoders_atari.decoders.carnival_decoder import CarnivalDecoder
from decoders_atari.decoders.demon_attack_decoder import DemonAttackDecoder
from decoders_atari.decoders.asterix_decoder import AsterixDecoder
from decoders_atari.decoders.freeway_decoder import FreewayDecoder
from decoders_atari.decoders.mspacman_decoder import MsPacmanDecoder
from decoders_atari.decoders.decoder import step as ram_step
from perception.conncomp.class_manager import ClassManager as _ClassManager
from perception.conncomp.deprecated_class_creation import construct_classes
from perception.conncomp.encode_trajectory import encode_trajectory
from perception.conncomp.image_processing import (
    create_hue_dictionary,
    color_image,
    save_images_with_class,
    get_segmented_image,
    display,
    draw_color_image,
    draw_img_with_overlayed_sah,
)
from perception.conncomp.object_matcher import ObjectMatcher as _ObjectMatcher
from perception.conncomp.tracker import Tracker as _Tracker
from perception.conncomp.utils import create_gif_from_files
from perception.utils import collect_video, str2bool
from tests.profiling.profile import measure_performance

FLAGS = flags.FLAGS

#####################
#                   #
#  Helper Functions #
#                   #
#####################


def init_decoder(game):
    if game == "Breakout":
        return BreakoutDecoder()
    elif game == "Pong":
        return PongDecoder()
    elif game == "Carnival":
        return CarnivalDecoder()
    elif game == "SpaceInvaders":
        return SpaceInvadersDecoder()
    elif game == "DemonAttack":
        return DemonAttackDecoder()
    elif game == "Asterix":
        return AsterixDecoder()
    elif game == "Freeway":
        return FreewayDecoder()
    elif game == "MsPacman":
        return MsPacmanDecoder()
    else:
        raise Exception("Decoder for game ({}) doesn't exist.".format(game))


#####################
#                   #
# Perception Engine #
#                   #
#####################


class PerceptionEngine(object):
    """Perception wrapper.

    Attributes:
        use_ram (bool): True to use decode trajectory. False, otherwise.
    """

    def __init__(self, game, PERCEPTION_PARAMS, trajectory):
        self.game = game
        self.PERCEPTION_PARAMS = PERCEPTION_PARAMS
        self.trajectory = trajectory

        self.use_ram = FLAGS.ram
        self.timestep = 1
        self.num_frames_seen = 0
        self.finished_bootstrap = False
        self.class_descriptions = {}
        self.object_classes = {}
        self.objects_to_omit = []
        self.observed_game_frames = {}
        self.label_to_hue = create_hue_dictionary() #Move to Trajectory
        self.init_dump_directories()

        # use ram state
        # if use_ram:
        self.decoder = init_decoder(game)

        # use images
        self.tracker = _Tracker(game)

    def set_object_class(self, object_class):
        self.object_class = object_class


    def ingest(
        self,
        obs,
        ram,
        reward,
        done,
        info,
        action,
        timestep,
        num_episode,
        object_classes,
    ):
        """Ingest all the information we need to build a trajectories.

        In this method we build 4 different trajectories:
            1. trajectory
            2. interpolated_trajectory
            3. extrapolated_trajectory
            4. interpolated_and_extrapolated_trajectory

        Args:
            obs (ndarray): image of game state.
            ram (ndarray): atari emulator RAM state.
            reward (int): numeric value for reward.
            done (bool): Whether the episode ended.
            info (dict): Additional information for game (lives, etc.)
            action (int): las action taken.
            timestep (int): current timestep in episode.
            num_episode (int): index of current episode.
        """
        # logging.info("[DEBUG] Timestep in perception engine: {}".format(timestep))
        self.store_obs(timestep, obs)
        self.set_object_class(object_classes)
        size = (obs.shape[0], obs.shape[1])

        self.ingest_ram(ram, reward, done, info, action, timestep, num_episode, size)
        self.ingest_obs(obs, reward, done, info, action, timestep, num_episode)
        self.trajectory.merge_ram_obs_trajectories()

        self.trajectory.build_trajectories()

        self.timestep += 1
        self.num_frames_seen += 1

    def ingest_ram(self, ram, reward, done, info, action, timestep, num_episode, size):
        """Update trajectory and class descriptions.
        """
        # Don't use RAM
        if not self.use_ram:
            return

        decoded_instances = self.decoder.decode(ram, timestep)
        decoded_instances, sprite_cache = self.decoder.get_sprite_cache(decoded_instances)
        info = self.decoder.get_info(info)

        step = ram_step(
            decoded_instances, reward, done, info, action, timestep, num_episode, size
        )
        class_descriptions = self.decoder.get_class_descriptions()

        self.trajectory.set_ram_step(step)
        self.trajectory.update_class_descriptions(class_descriptions)
        self.trajectory.update_sprite_cache(sprite_cache)

    def ingest_obs(self, obs, reward, done, info, action, timestep, num_episode):
        self.tracker.set_img(obs)
        self.tracker.set_object_classes(self.object_classes)

        step = self.tracker.step(
            obs, reward, done, info, action, timestep, num_episode
        )
        class_descriptions = self.tracker.class_manager.get_class_descriptions()
        sprite_cache = self.tracker.get_sprite_cache()

        self.trajectory.set_obs_step(step)
        self.trajectory.update_class_descriptions(class_descriptions)
        self.trajectory.update_sprite_cache(sprite_cache)

    def store_obs(self, timestep, obs):
        """Store last 15 game frames to draw overlayed images.
        """
        self.observed_game_frames[timestep] = obs

        # Remove observations we no longer need.
        min_timestep = min(self.observed_game_frames.keys())
        max_timestep = timestep - 15
        if max_timestep < 0: return

        for i in range(min_timestep, max_timestep):
            if i in self.observed_game_frames:
                del self.observed_game_frames[i]

    # Draw
    # -----


    def draw_game_frames(self, img_config={}):
        """Create images for game frame.

        Args:
            prefix (str): image filename prefix. i.e. "_burn_"
            img_config (dict, optional): additional information printed in frame.
                Defaults to {}.
        """
        timestep = img_config["timestep"]
        # TODO(JP): img_config has a timestep key.
        if len(self.trajectory.get_trajectory()) == 0:
            return
        # if in_generic_burn(timestep):
        #     pass
        if in_class_burn(timestep):
            self.draw_game_frame_with_logs(img_config=img_config)
            # self.tracker.draw_game_frames(self.timestep - 1, self.outpath, img_config=img_config, prefix="_burn_")
        else:
            self.draw_game_frame_with_logs(img_config=img_config)
            # self.tracker.draw_game_frames(self.timestep - 1, self.outpath, img_config=img_config)

    def draw_game_frame_with_logs(self, img_config={}, prefix=""):
        idx = self.timestep - 1
        step = self.trajectory.get_trajectory()[-1]

        world_frozen = (
            img_config["world_frozen"] if "world_frozen" in img_config.keys() else False
        )
        agent_frozen = (
            img_config["agent_frozen"] if "agent_frozen" in img_config.keys() else False
        )
        take_none_action = (
            img_config["take_none_action"]
            if "take_none_action" in img_config.keys()
            else False
        )
        random_action = (
            True if self.timestep < FLAGS.class_burn + FLAGS.action_burn else False
        )
        planner_info = (
            img_config["planner_info"] if "planner_info" in img_config.keys() else {}
        )
        poi_info = img_config["poi_info"] if "poi_info" in img_config.keys() else {}
        rules_info = (
            img_config["rules_info"] if "rules_info" in img_config.keys() else set()
        )
        effects_in_timestep = (
            img_config["effects_in_timestep"]
            if "effects_in_timestep" in img_config.keys()
            else []
        )
        conditions_in_timestep = (
            img_config["conditions_in_timestep"]
            if "conditions_in_timestep" in img_config.keys()
            else []
        )
        object_classes = (
            img_config["object_classes"]
            if "object_classes" in img_config.keys()
            else {}
        )
        game_desc = img_config["game_desc"] if "game_desc" in img_config.keys() else {}
        grapher = img_config["grapher"] if "grapher" in img_config.keys() else None
        imagined_non_empty_states = (
            img_config["imagined_non_empty_states"]
            if "imagined_non_empty_states" in img_config.keys()
            else []
        )
        timestep = img_config["timestep"] if "timestep" in img_config.keys() else -1

        # Experiment directory
        experiment_filename = self.outpath_experiment + "/{}{}_{}.png".format(
            prefix, self.game, idx
        )
        colored_img = draw_color_image(
            trajectory_timestep=step,
            label_to_hue=self.label_to_hue,
            filename=experiment_filename,
            random_action=random_action,
            world_frozen=world_frozen,
            agent_frozen=agent_frozen,
            take_none_action=take_none_action,
            controller_error_bars=True,
            controller_error_deltas=img_config["controller_error_deltas"],
            planner_info=planner_info,
            rules_info=rules_info,
            poi_info=poi_info,
            effects_in_timestep=effects_in_timestep,
            conditions_in_timestep=conditions_in_timestep,
            object_classes=object_classes,
            game_desc=game_desc,
            grapher=grapher,
            imagined_non_empty_states=imagined_non_empty_states,
            timestep=timestep,
            sprite_cache=self.trajectory.get_sprite_cache()
        )
        # self.imgs_filenames.append(experiment_filename)


    def draw_interpolated_and_extrapolated_trajectory(self):
        """
        In order for the images to be accurate we need to draw the last 10 timesteps
        so that we can allow the interpolation of objects to be displayed as we think
        it happened in our head.

        We need to lag behind 5 steps in drawing the interpolated and
        extrapolated trajectory because we need to wait if we are going to have
        a second object to perform the interpolation otherwise we would only
        be extrapolating.
        """
        interpolated_and_extrapolated_trajectory = self.trajectory.interpolated_and_extrapolated_trajectory
        timestep_of_interest = self.timestep - 10
        if timestep_of_interest >= 1:
            outpath = self.experiment_interpolated_and_extrapolated_trajectory
            if timestep_of_interest < len(
                interpolated_and_extrapolated_trajectory
            ):
                draw_color_image(
                    trajectory_timestep=interpolated_and_extrapolated_trajectory[
                        timestep_of_interest
                    ],
                    label_to_hue=self.label_to_hue,
                    filename="{}/{}_{}.png".format(
                        outpath, self.game, timestep_of_interest
                    ),
                    add_labels=True,
                    sprite_cache=self.trajectory.get_sprite_cache()
                )
            else:
                logging.info(
                    "Not enough steps to draw interpolated and extrapolated trajectory."
                )


    def draw_overlayed_frame(self):
        """Draw decoded state overlayed on game state."""
        STEPS_TO_LAG = 10
        timestep_of_interest = self.timestep - STEPS_TO_LAG

        # NOTE(JP): Pick the trajectory you want to overlay.
        # trajectory_of_interest = self.trajectory.get_trajectory() # Perception++
        trajectory_of_interest = self.trajectory.get_ram_trajectory()
        # trajectory_of_interest = self.obs_trajectory # Perception++

        if timestep_of_interest < 1:
            return

        if timestep_of_interest < len(trajectory_of_interest):
            obs_timestep = timestep_of_interest
            composite_step = trajectory_of_interest[timestep_of_interest]
            assert obs_timestep == composite_step["timestep"] , \
                "Inconsistent timesteps obs: {} <> trajectory {}".format(
                    obs_timestep, composite_step["timestep"]
                )
            draw_img_with_overlayed_sah(
                img=self.observed_game_frames[obs_timestep],
                trajectory_timestep=trajectory_of_interest[timestep_of_interest],
                label_to_hue=self.label_to_hue,
                filename="{}/{}_{}.png".format(
                    self.experiment_overlay, self.game, timestep_of_interest
                ),
                add_labels=True,
                sprite_cache=self.trajectory.get_sprite_cache()
            )

    # GUI utilities
    # -----

    def init_dump_directories(self):
        """Init output directories for GUI

        TODO (JP): Write a function that encapsulates checking if the directory already exists then create it.
        """
        cwd = os.getcwd()
        gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"
        base_path = "perception/tmp/{}/".format(self.game)
        experiment_path = "experiments/{}/{}/{}/{}/".format(
            FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
        )

        self.perception_dir = "{}/perception/tmp/{}/".format(cwd, self.game)
        if not os.path.exists(self.perception_dir):
            os.makedirs(self.perception_dir)

        self.outpath = "perception/tmp/{}/instances".format(self.game)
        if not os.path.exists(self.outpath):
            os.makedirs(self.outpath)

        self.outpath_classes = base_path + "classes"
        if not os.path.exists(self.outpath_classes):
            os.makedirs(self.outpath_classes)

        self.outpath_persistent_objects = base_path + "persistent_objects"
        if not os.path.exists(self.outpath_persistent_objects):
            os.makedirs(self.outpath_persistent_objects)

        self.outpath_interpolated_trajectory = base_path + "interpolated_trajectory"
        if not os.path.exists(self.outpath_interpolated_trajectory):
            os.makedirs(self.outpath_interpolated_trajectory)

        # self.experiment_interpolated_trajectory = experiment_path + "interpolated_trajectory"
        # if not os.path.exists(self.experiment_interpolated_trajectory):
        #     os.makedirs(self.experiment_interpolated_trajectory)

        # self.outpath_interpolated_and_extrapolated_trajectory = base_path + "interpolated_and_extrapolated_trajectory"
        # if not os.path.exists(self.outpath_interpolated_and_extrapolated_trajectory):
        #     os.makedirs(self.outpath_interpolated_and_extrapolated_trajectory)

        # self.outpath_experiment = experiment_path + "imgs"
        # if not os.path.exists(self.outpath_experiment):
        #     os.makedirs(self.outpath_experiment)

        # self.experiment_interpolated_and_extrapolated_trajectory = (
        #     experiment_path + "interpolated_and_extrapolated_trajectory"
        # )
        # if not os.path.exists(self.experiment_interpolated_and_extrapolated_trajectory):
        #     os.makedirs(self.experiment_interpolated_and_extrapolated_trajectory)

        # self.experiment_overlay = experiment_path + "overlay"
        # if not os.path.exists(self.experiment_overlay):
        #     os.makedirs(self.experiment_overlay)

        self.outpath_all_views = base_path + "all_views"
        if not os.path.exists(self.outpath_all_views):
            os.makedirs(self.outpath_all_views)

        self.outpath_class_descriptions = base_path + "class_descriptions"
        if not os.path.exists(self.outpath_class_descriptions):
            os.makedirs(self.outpath_class_descriptions)

        self.outpath_hashes_to_sprites = base_path + "hashes_to_sprites"
        if not os.path.exists(self.outpath_hashes_to_sprites):
            os.makedirs(self.outpath_hashes_to_sprites)

        self.outpath_trajectory = base_path + "trajectory"
        if not os.path.exists(self.outpath_trajectory):
            os.makedirs(self.outpath_trajectory)

        self.outpath_interpolated_and_extrapolated_sah = (
            base_path + "interpolated_and_extrapolated_sah"
        )
        if not os.path.exists(self.outpath_interpolated_and_extrapolated_sah):
            os.makedirs(self.outpath_interpolated_and_extrapolated_sah)

        self.outpath_interpolated_sah = base_path + "interpolated_sah"
        if not os.path.exists(self.outpath_interpolated_sah):
            os.makedirs(self.outpath_interpolated_sah)

        self.outpath_class_descriptions = base_path + "class_descriptions"
        if not os.path.exists(self.outpath_class_descriptions):
            os.makedirs(self.outpath_class_descriptions)

        # Should we use cache?
        # self.flag_run_perception = not (FLAGS.cache and os.path.isfile(cache_file))

    def build_objects_for_gui(self):
        """Create objects for gui."""
        # get new trajectory from tracker
        new_trajectory = self.tracker.new_trajectory

        # create sprite counters and related objects
        (
            self.color_sprite_counter,
            self.grayscale_sprite_counter,
            self.hashes_to_sprites,
        ) = self.tracker.create_sprite_counter(new_trajectory)

        # deprecate class-creation
        self.object_to_class, self.class_to_object, self.all_views = construct_classes(
            new_trajectory, self.color_sprite_counter
        )

    def dump_pickles_for_gui(self, interpolated_sah, interpolated_and_extrapolated_sah):
        """Dump all the relevant pickles for gui debugging.
        TODO: Not working. Some of the pickles are not that useful.
        """
        game_timesteps_burn = "{}_{}_{}".format(
            FLAGS.game_name, FLAGS.num_timesteps, FLAGS.class_burn, FLAGS.generic_burn
        )

        with open(
            self.outpath_interpolated_and_extrapolated_sah
            + "/interpolated_and_extrapolated_sah_{}.p".format(game_timesteps_burn),
            "wb",
        ) as f:
            pickle.dump(interpolated_and_extrapolated_sah, f)

        with open(
            self.outpath_interpolated_sah
            + "/interpolated_sah_{}.p".format(game_timesteps_burn),
            "wb",
        ) as f:
            pickle.dump(interpolated_sah, f)

        with open(
            self.outpath_class_descriptions
            + "/class_descriptions_{}.p".format(game_timesteps_burn),
            "wb",
        ) as f:
            pickle.dump(self.class_descriptions, f)

        self.compressed_trajectory = encode_trajectory(
            self.interpolated_trajectory, self.object_to_class, interpolated_sah
        )

        with open(
            self.outpath_trajectory + "/trajectory_{}.p".format(game_timesteps_burn),
            "wb",
        ) as f:
            pickle.dump(self.compressed_trajectory, f)

        with open(
            self.outpath_hashes_to_sprites
            + "/hashes_to_sprites_{}.p".format(game_timesteps_burn),
            "wb",
        ) as f:
            pickle.dump(self.hashes_to_sprites, f)

        with open(
            self.outpath_all_views + "/all_views_{}.p".format(game_timesteps_burn), "wb"
        ) as f:
            pickle.dump(self.all_views, f)

    def dump_images_interpolated_and_extrapolated_trajectory(self):

        save_images_with_class(
            self.interpolated_and_extrapolated_trajectory,
            self.label_to_hue,
            self.game,
            self.experiment_interpolated_and_extrapolated_trajectory,
            class_labels=False,
        )

    def dump_images_for_gui(self):
        """Dump images for Gui inference and create GIFs of perception output."""
        # classes view: save images
        save_images_with_class(
            self.tracker.trajectory,
            self.label_to_hue,
            self.game,
            self.outpath_classes,
            class_labels=True,
        )

        # persistent_objects view: save images
        save_images_with_class(
            self.tracker.trajectory,
            self.label_to_hue,
            self.game,
            self.outpath_persistent_objects,
            objects_to_omit=self.objects_to_omit,
            class_labels=False,
        )

        # interpolated_and_extrapolated_trajectory view: save images
        save_images_with_class(
            self.interpolated_and_extrapolated_trajectory,
            self.label_to_hue,
            self.game,
            self.outpath_interpolated_and_extrapolated_trajectory,
            class_labels=False,
        )

        # interpolated view: save images
        save_images_with_class(
            self.interpolated_trajectory,
            self.label_to_hue,
            self.game,
            self.outpath_interpolated_trajectory,
            class_labels=False,
        )

        # interpolated view: save images
        save_images_with_class(
            self.interpolated_trajectory,
            self.label_to_hue,
            self.game,
            self.experiment_interpolated_trajectory,
            class_labels=False,
        )


#####################
#                   #
#     Functions     #
#                   #
#####################


def in_class_burn(timestep):
    if timestep < FLAGS.class_burn:
        return True
    return False

#####################
#                   #
#        Test       #
#                   #
#####################


def main(argv):
    pass


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
