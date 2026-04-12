from model import run_parsing
from hyperparameters import Hyperparameters
from utils import *
import gym
import numpy as np
import imageio
import logging
import pickle
import os
from IPython import embed
import pickle



def main():
    seed = 0
    np.random.seed(seed)

    Hyperparameters.epsilon = 20
    # Max number of shapes to try to parse
    Hyperparameters.max_shapes = 50
    # Min number of times a shape should appear to be considered
    Hyperparameters.min_num_shape_occurences = 5
    # Max number of frames that a shape can consecutively disappear
    Hyperparameters.max_consec_disappearances = 3
    # For scoring shapes
    Hyperparameters.unique_loc_weight = 0
    Hyperparameters.shape_size_weight = 100


    # Data collection
    burn_in = 20 # Take 20 random actions at the beginning of the episode
    horizon = 50
    # env_names = ['Pong', 'Breakout']
    env_names = ['SpaceInvaders']
    num_episodes = 1

    # Logging
    logging.basicConfig(level=logging.INFO)
    basedir = 'out'


    # Run everything
    for env_name in env_names:
        for episode in range(num_episodes):
            # Set up outdir
            outdir = os.path.join(basedir, env_name, str(episode))

            try:
                os.makedirs(outdir)
            except Exception as e:
                pass

            # Collect raw data
            env = gym.make("{}-v0".format(env_name))

            ##note: env.observation_space = Box(210, 160, 3): a 210x160x3 image
            trajectory, _ = collect_video(env, num_timesteps=horizon+burn_in, seed=episode)
            trajectory = trajectory[burn_in:]
            original_traj = trajectory
            # if episode < 3: continue # temp for debugging!
            write_video(trajectory, os.path.join(outdir, '0.data.gif'))
            # with open(os.path.join(outdir,'0.data.p'), 'wb') as f:
                # pickle.dump(trajectory, f)

            # embed()

            # Parse
            logging.info("Parsing")
            parse = run_parsing(original_traj, outdir)
            # parse = run_parsing_modified(original_traj)

            # # for i, ssp in enumerate(parse.single_shape_parses):
            # #     is_static = np.all(np.array(ssp.trajectory) == ssp.trajectory[0])
            # #     logging.info(i, is_static)
            # #
            # #
            # state_action_history = {}
            # for timestep in range(horizon):
            #     state_action_history[timestep] = ({}, None)
            #     state_action_history[timestep][0]['instances'] = {}

            #     for element_number in range(len(parse.single_shape_parses)):
            #         element = parse.single_shape_parses[element_number]

            #         if element.trajectory[timestep] is None:
            #             continue

            #         # VERY CONFUSING: trajectory is saved as (x, y) but axes are confusing
            #         #
            #         #                   Y
            #         #    +-------------------->
            #         #    |
            #         #    |
            #         #    |
            #         #    |       +-------+ TOP LEFT
            #         #    |       |       |
            #         #    |       |       |
            #         #    |       |       |
            #         #    |       |       |
            #         #    |       +-------+
            #         #    |     BOTTOM
            #         # X  |     RIGHT
            #         #    v

            #         element_y, element_x = element.trajectory[timestep][0], element.trajectory[timestep][1]

            #         element_id = element.ssp_id

            #         element_color = element.shape.color

            #         # if np.all(element.shape.mask):
            #         #     element_shape = 'rect'
            #         # else:
            #         #     element_shape = 'circle'

            #         # right now, only dealing with rectangles
            #         # TODO: deal with circles or other shapes
            #         element_shape = 'rect'

            #         window_height, window_width = original_traj[0].shape[0], original_traj[0].shape[1]


            #         # top left x is lesser x, top left y is greater y

            #         element_y = -element_y

            #         element_y += window_height/2

            #         element_x -= window_width/2

            #         br_x = element_x + element.shape.width

            #         br_y = element_y - element.shape.height

            #         element_bbox = ((element_x, element_y), (br_x, br_y))

            #         element_position = (element_x + element.shape.width/2, \
            #                             element_y - element.shape.height/2)

            #         sah_element = {
            #             'position': element_position,
            #             'color': element_color,
            #             'shape_name': element_shape,
            #             'bounding_rect': element_bbox,
            #         }

            #         state_action_history[timestep][0]['instances'][element_id] = sah_element

            # filename = '{}_sah.p'.format(episode)
            # with open(filename, 'wb') as f:
            #     pickle.dump(state_action_history, f, protocol=2)

            # filename = '{}_parse.p'.format(episode)
            # with open(filename, 'wb') as f:
            #     pickle.dump(parse, f)

            # # Visualize
            # filename = '{}.gif'.format(episode)
            # outfile = os.path.join(outdir, filename)
            # parse.write_video(original_traj, outfile)


if __name__ == "__main__":
    main()
