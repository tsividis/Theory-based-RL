"""
experience_replay.py
-----
Detailed explanation of experience replay...

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter
import random
import time
import copy
import os
import glob
import cv2
import shutil
import sys

# Third party
from absl import logging, flags
from IPython import embed
import numpy as np
from tqdm import tqdm
from scipy.spatial import distance

# Local
from likelihood import error_signal
from theory import Theory
from vgtranspiler.lexicon.vgdl.vgdl_property import Color
from vgtranspiler.engine.game import BasicGame, graphics
from vgtranspiler.engine.scene import BasicScene
sys.path.append('..')
from make_movie import display_state, _images_to_video, mod_display_state
from inference.detection_inference.rules_theory import Condition_Repr

FLAGS = flags.FLAGS
HAS_ER_BEEN_RUN = False


#####################
#                   #
# experience replay #
#                   #
#####################


def experience_replay(
    state_action_history,
    theory,
    window_size,
    detected_conditions=[],
    window_evaluate_interval=1,
    num_samples=25,
    discount_factor=1.0,
    instance_name=None,
    tunnelling_error_penalty=0.7,
    continuous_motion=False,
    class_name=None,
    controller_id=None,
    cache=None,
    verbose=False
):
    """For evaluating a theory's ability to predict a history.

    Interval state evaluation calculates the error every at every K steps where K is the
    size of the interval (window_evaluate_interval). If there are residual states after
    the window is over, then evaluate the last observed residual state.

    Args:
        state_action_history (list): a list of (state, action) tuples.
        theory (Object): a VGDL Theory object.
        window_size (int, optional): number of states that we will retrocede and
            simulate in order to get to the evaluation state. Defaults to 3.
        window_evaluate_interval (int, optional): how often to evaluate error within a window.
            Defaults to 5.
        reset_interval (int, optional): interval between scene resets. Defaults to 1. How often we reset the state to measure error.
        num_samples (int, optional): For non-deterministic games? Defaults to 25.
        discount_factor (float, optional): Discount future state mismatch. Defaults to 0.8.
        instance_name (string, optional): restrict error signal to this instance name.
			Defaults to None; all instances are considered.

    Returns:
        list: list of the error signals for each state.
    """
    def init_record_window():
        # TODO: change error message inform which window size is not valid.
        # make sure all window numbers to record are valid i.e less than number of trajectory steps
        assert [t < len(states)-window_size for t in record] == [True]*len(record), \
            "At least 1 record value is not less than number of trajectory steps. len(states)={}, False denoted index causing error: {}".format(len(states),[t < len(states)-window_size for t in record] )

        if os.path.exists('inference/experience_replay/{}'.format(FLAGS.game_name)) and HAS_ER_BEEN_RUN==False:
            shutil.rmtree('inference/experience_replay/{}'.format(FLAGS.game_name))

    def record_window():
        """save image of current scene if record is true."""
        if initial_state_idx in record and HAS_ER_BEEN_RUN==False:
            parent_dir = display_state_wrapper(display_state)(imagined_scene.get_state(),imagined_scene,actions[i],initial_state_idx,i)


    window_evaluate_interval = window_size  # Enforces single end state evaluation in window.
    imagined_scene = theory.scene
    replay_errors = []
    timestep_to_error = {}

    states = [s[0] for s in state_action_history]
    actions = [s[1] for s in state_action_history]
    # adjust_states(states)

    global HAS_ER_BEEN_RUN
    record = [int(w) for w in FLAGS.record_windows]
    init_record_window()

    if verbose:
        logging.debug("%"* 50)
        logging.debug("Experience replay errors: ")
        logging.debug("(Window size: {})".format(window_size))

    # find timesteps where tunnelling begins
    if instance_name != None:
        tunnel_starts = find_tunnel_starts(theory, instance_name, detected_conditions)
    else:
        tunnel_starts = {}

    tunnelling = None
    steps_not_missing = 0
    for timestep in range(window_size - 1, len(state_action_history) - 1):

        # Check if timeste is cached
        sah_timestep = state_action_history[timestep + 1][0]["timestep"]
        groundtruth_state = states[timestep + 1]

        if count_objects_in_state(groundtruth_state, class_name) == 0:
            # print "skip timestep: {}".format(sah_timestep)
            mean_step_error = 1e-7
        else:
            mean_step_error = cache.get_error(class_name, controller_id, sah_timestep)

            # if it's not then calculate it and cache it.
            if mean_step_error is None:
                initial_state_idx = timestep - window_size + 1
                imagined_scene.set_state(
                    states[initial_state_idx],
                    planner_state=False,
                    create_mode=True,
                    instance_name=instance_name,
                    continuous_motion=continuous_motion
                )

                window_errors = []
                for i in range(initial_state_idx, timestep + 1):
                    record_window()
                    action = actions[i]
                    imagined_scene.step(action=action)

                    is_end_of_interval = (i - initial_state_idx + 1) % window_evaluate_interval == 0
                    if is_end_of_interval:
                        groundtruth_state = states[i+1]
                        imagined_state = imagined_scene.get_state()
                        step_error = calculate_error(groundtruth_state, imagined_state ,instance_name, discount_factor)
                        window_errors.append(step_error)

                evaluate_last_state = (timestep - initial_state_idx + 1) % window_evaluate_interval != 0
                if evaluate_last_state:
                    groundtruth_state = states[timestep+1]
                    imagined_state = imagined_scene.get_state()
                    step_error = calculate_error(groundtruth_state, imagined_state, instance_name, discount_factor)
                    window_errors.append(step_error)

                # check if tunnelling
                if timestep in tunnel_starts:
                    tunnelling = timestep
                elif tunnelling != None:
                    # check relative velocity between involved classes
                    try:
                        v1, v2 = [states[timestep]['instances'][p.id]['forward_velocity'] for p in tunnel_starts[tunnelling]]
                        if v1[0] != v2[0] or v1[1] != v2[1]:
                            tunnelling = None
                    except:
                        tunnelling = None

                mean_step_error = np.mean(window_errors)

                # HACK(JP): potential error if the error is 0 but the objects still moved.xc
                # steps_not_missing += (mean_step_error != 1e-7)

                if tunnelling != None:
                    mean_step_error *= tunnelling_error_penalty

                # cache.set_timestep(class_name, controller_id, timestep, mean_step_error)

                if mean_step_error != 1e-7:
                    timestep_to_error[sah_timestep] = mean_step_error / (window_size * 1.0)

            # continue after calculation or cache load
            # replay_errors.append(mean_step_error)
            # else:
            #     logging.info("Timestep: {} Cached error: {}".format(sah_timestep, mean_step_error))

        if verbose:
            logging.debug("Error in timestep {} (per-object error): {}".format(timestep, mean_step_error))

    # HACK (Ajay): Set to true on first run to avoid recording every time
    HAS_ER_BEEN_RUN = True
    return timestep_to_error  #replay_errors, steps_not_missing,

def find_tunnel_starts(theory, class_name, detected_conditions):
    tunnel_starts = {}
    game_object = [c for c in theory.game_desc['descriptions']['classes'] if c['name'] == class_name][0]
    if game_object['props']['elasticity'] == 1:
        for t in detected_conditions:
            dcs = detected_conditions[t]
            for dc in dcs:
                if dc.name == 'Collision' and (class_name in [p.class_name for p in dc.params]):
                    if Condition_Repr('PhysicsCollision', dc.params) not in dcs:
                        tunnel_starts[t] = dc.params
    return tunnel_starts

def adjust_states(states):
    """Adjust state for scene state setting.

    Temporary state adjustment. Everything that is being done in this function
    should eventually be streamlined.
        1. Forward_velocity -> velocity
        2. Age = 0.

    Args:
        state(dict): description of game state.
    -----
    TODO(JP): delete this function.
    """
    def adjust_velocity(v):
        MULTIPLIER = 100
        return (v[0] * MULTIPLIER, v[1]* MULTIPLIER)

    def adjust_state(state):
        for obj in state['instances'].values():
            if obj['velocity'] == (0,0):
                obj['velocity'] = adjust_velocity(obj['back_velocity'])
            # obj['age'] = 0 # TODO: set this attribute correctly.

    for s in states:
        adjust_state(s)


def calculate_error(groundtruth_state, imagined_state, class_name, discount_factor):
    """
    Calculate the per-object error for a class between imagined state and groundtruth.

    Args:
        groundtruth_state (dict): the ground truth state of the game.
        imagined_state (dict): the imagined state after taking actions (# window size)
            in simulated game scene.
        discount_factor (float): used to discount errors in the future.

    Returns:
        float: per-object error.
    """
    e = error_signal(groundtruth_state, imagined_state, instance_name=class_name)
    num_objects = get_number_of_objects(groundtruth_state, imagined_state, class_name)
    per_object_error =  e/num_objects
    adjusted_per_object_error = (discount_factor * per_object_error)
    return adjusted_per_object_error


def get_number_of_objects(groundtruth_state, imagined_state, class_name):
    """
    Return the number of objects of the class of interest that are present in
    both the groundtruth and imagined states.

    TODO: We should only be counting the objects that are in both states.
    NOTE: What happens when we shoot a bullet and we can associate it with the object in the scene.
    """
    groundtruth_num_objects = count_objects_in_state(groundtruth_state, class_name)
    # imagined_num_objects = count_objects_in_state(imagined_state, class_name)
    return groundtruth_num_objects  #min(groundtruth_num_objects, imagined_num_objects)


def count_objects_in_state(state, class_name):
    counter = Counter()
    for _, obj in state["instances"].iteritems():
        counter[obj["name"]] += 1
    num_objects = counter[class_name] * 1.0  #if counter[class_name] > 0 else 1.0
    return num_objects


# Record replay windows
# -----

def display_state_wrapper(display_state):
    """wraps make_movie.py's function and changes image file saving mechanism
       and display resolution
    """

    def wrapper(state, scene, action, initial_state_idx, inside_idx):
        """
        Args:
            state, scene: same as display_state from make_movie.py
            action (int): action at state in sah
            initial_state_idx (int): index of first state of window
            inside_idx (int): index of state relative to window

        Returns:
            str: parent directory of directory where images are stored
        """
        _state = copy.deepcopy(state)
        _scene = BasicScene(scene.lexicon)
        if _state['props']['size']:
            w, h = _state['props']['size']
            _state['props']['size'] = (w, h) # NOTE: why does this make the display larger but not the game

        game = display_state(_state, _scene)

        parent_dir = "inference/experience_replay"
        image_path = parent_dir + "/{}/{}/".format(FLAGS.game, initial_state_idx)
        if not os.path.exists(image_path):
            os.makedirs(image_path)
        game.scene.graphics.save_display(image_path+"{}_{}.png".format(inside_idx, action))

        return parent_dir

    FLAGS.game = FLAGS.game_name
    return wrapper


def images_to_video_wrapper(_images_to_video):
    """wraps make_movie.py's function and changes parent_dir to access images from
    """

    def wrapper(fps=1, parent_dir='inference/experience_replay'):
        """
        Args:
            fps, parent_dir: same as _image_to_video from make_movie.py
        """
        _images_to_video(fps, parent_dir)

    FLAGS.game = FLAGS.game_name
    return wrapper
