"""
detection_engine.py
-----
This file contains the entry-points for inference.

TODO: Add test to this file.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard Library
import os
# from time import time

# Third party
import cPickle as pickle
from IPython import embed

# Local
from detection_inference.rules_theory import Rules_Theory
from detection_inference.effect_detectors import analyze_state_action_history_effects
from detection_inference.condition_detectors import (
    analyze_state_action_history_conditions,
)
from inference.object_properties_inference.property_detector import PropertyDetector
from model_learner import *

#####################
#                   #
#     Constants     #
#                   #
#####################

TIMESTEP_LENGTH = 1.0
EFFECT_MISMATCH_WEIGHT = 1.0
ERROR_EPSILON = 1.5

#####################
#                   #
#     Functions     #
#                   #
#####################


def run_inference(
    rules=None,
    parameters=None,
    state_action_history=[],
    generated_states=[],
    objects_to_omit=[],
    class_descriptions={},
    class_ids=[],
    mean_cooldown=True,
):
    """Entry-point into detection inference module.

    Args:
        rules ([type], optional): previously learned rules. Defaults to None.
        parameters ([type], optional): ModelLearner parameters. Defaults to None.
        state_action_history (list, optional): list of (action, state) tuples. Defaults to [].
        generated_states (list, optional): generated_states for testing. Defaults to [].
        objects_to_omit (list, optional): list of object ids to omit during inference. Defaults to [].
        class_descriptions (dict, optional): descriptive information about perception
            notion of ObjectClass. Defaults to {}.
        class_ids (list, optional): list of class ids to constrain controller search. Defaults to [].
        mean_cooldown (bool, optional): True to use mean cooldown instead of searching
            over all possible cooldowns. Defaults to True.

	Returns:
		float: learning score.
		ModelLearner: Model learner object
    """

    if generated_states:
        score, m = run_inference_on_generated_states(rules, parameters, generated_states)

    elif state_action_history:
        score, m = run_inference_on_state_action_history(
            rules,
            parameters,
            state_action_history,
            objects_to_omit,
            class_descriptions,
            class_ids,
            mean_cooldown,
        )

    return score, m

def run_inference_on_generated_states(rules, parameters, generated_states):
    """Run inference on generated states. Testing purpose.
    """
    m = ModelLearner(rules, parameters)
    m.populate_dictionaries(generated_states)
    m.learn_theory()
    m.print_readout()
    score = m.calculate_rule_learning_score()
    return score, m


def run_inference_on_state_action_history(
    rules=None,
    parameters=None,
    state_action_history=[],
    objects_to_omit=[],
    class_descriptions={},
    class_ids=[],
    mean_cooldown=True,
):
    # Property Detector
    # -----
    calc_intertemp_properties(state_action_history)
    detected_conditions, detected_effects = run_event_detectors(state_action_history)
    solid_classes = find_solid_classes(detected_conditions)
    pd = PropertyDetector(
        state_action_history,
        class_descriptions,
        class_ids=class_ids,
        mean_cooldown=mean_cooldown,
    )

    # ModelLearner
    # -----
    m = FormattedModelLearner(parameters=parameters)
    m.best_pd_theory = pd.best_theory
    m.populate_dictionaries_from_detected_events(state_action_history, detected_conditions, detected_effects)
    m.learn_theory()
    # m.print_readout()
    # m.test_rulesets()

    score = None  ## for now
    # update rules theory datastructures to reflect detected conditions and effects
    # for timestep in range(len(state_action_history)-1):
    # th.update_timestep(timestep, detected_conditions[timestep], detected_effects[timestep])

    return score, m


def run_event_detectors(state_action_history, delta_timesteps_to_classes, object_classes={}, sprite_cache={}, detected_conditions={}, detected_effects={}):
    """Run condition and event detectors; state_action_history is modified.

    First we run effect detection so that we can find a list of velocity adjustments
    (from Teleport, for example) that need to be applied to the state action history.
    Them we recalculate the interpolated properties (velocity and acceleration) taking
    the adjustments into account. Finally, run detectors for conditions and effects.
    ----
    TODO(JP): player_classes function param is deprecated.
    """
    player_classes = [object_classes['agent_class']] if 'agent_class' in object_classes else []
    _, velocity_adjustment_list = analyze_state_action_history_effects(
        state_action_history,
        delta_timesteps_to_classes,
    )
    calc_intertemp_properties(state_action_history, velocity_adjustment_list)
    detected_conditions = analyze_state_action_history_conditions(
            state_action_history,
            object_classes,
            sprite_cache,
            detected_conditions
    )
    detected_effects, velocity_adjustment_list = analyze_state_action_history_effects(
        state_action_history,
        delta_timesteps_to_classes,
        player_classes,
        detected_conditions,
        detected_effects
    )

    return detected_conditions, detected_effects, velocity_adjustment_list


def run_inference_on_pickle(game="", parameters=None,state_action_history=[], effect_range=None):
    """Run inference.
    """
    detected_conditions = state_action_history["detected_conditions"]
    detected_effects = state_action_history["detected_effects"]
    state_action_history = state_action_history["state_action_history"]

    batch_m = FormattedModelLearner(parameters=parameters, effect_range=effect_range)

    batch_m.populate_dictionaries_from_detected_events(state_action_history, detected_conditions, detected_effects)
    batch_m.learn_theory()
    # batch_m.print_best_rules()

    score = None

    return score, batch_m

# Helper functions
# -----
# NOTE(JP): I wonder if this functions should be moved to another file.

def find_solid_classes(detected_conditions):
    """get classes whose instances participate in physics collisions
    """
    solid_classes = []
    for t in range(len(detected_conditions)):
        for dc in detected_conditions[t]:
            if dc.name != "PhysicsCollision":
                continue
            class_1 = dc.params[0].class_name
            class_2 = dc.params[1].class_name
            solid_classes.append(str(class_1))
            solid_classes.append(str(class_2))

    return list(set(solid_classes))


def calc_intertemp_properties(state_action_history, velocity_adjustment_list=None):
    """
    Given a state action history, calculate and update the objects' forward and back velocities. For
    an object at a given timestep t, the forward velocity is displacement(t, t+1)/time, and the back
    velocity is displacement(t-1, t)/time. If there is a velocity adjustment list (teleport or the like
    identified), update the forward & back velocities to their values in the previous timestep.

    -----
    NOTE: Updates the state_action_history in place, no return value.
    """
    # Window so that we dont compute intertemp_properties for every timestep
    WINDOW_SIZE = 10
    num_timesteps = len(state_action_history)
    timesteps = [s["timestep"] for s, _ in state_action_history]
    first_timestep = min(timesteps)

    # Edge Case: the back velocity for the first timestep is undefined
    current_state = state_action_history[0][0]["instances"]
    for item, value in current_state.items():
        value["back_velocity"] = (0.0, 0.0)

    for state, action in state_action_history[-(WINDOW_SIZE + 1):-1]:
        timestep = state["timestep"]
        idx = timestep - first_timestep
        last_state = (state_action_history[idx - 1][0]["instances"] if idx - 1 > 0 else {})
        current_state = state_action_history[idx][0]["instances"]
        next_state = state_action_history[idx + 1][0]["instances"]

        # grab each item ID and the object (a dictionary datastructure)
        for item, value in current_state.items():

            # if item is in the adjustment list, set velocities to past value
            if velocity_adjustment_list is not None and item in velocity_adjustment_list[timestep]:
                value["forward_velocity"] = last_state[item]["forward_velocity"]

            # if item is reflected in next state, calculate and update forward velocity
            elif item in next_state:
                old_position = current_state[item]["position"]
                new_position = next_state[item]["position"]
                velocity = (
                    (new_position[0] - old_position[0]) / TIMESTEP_LENGTH,
                    (new_position[1] - old_position[1]) / TIMESTEP_LENGTH,
                )
                current_state[item]["forward_velocity"] = velocity

            # if item is not reflected in next state, set forward velocity to 0
            else:
                current_state[item]["forward_velocity"] = (0.0, 0.0)

            # update back velocities accordingly (if item doesn't exist in previous state, set to 0)
            if item in next_state:
                next_state[item]["back_velocity"] = value["forward_velocity"]
            if item not in last_state:
                value["back_velocity"] = (0.0, 0.0)

    # Edge Case: the forward velocity for the last timestep is undefined
    current_state = state_action_history[num_timesteps - 1][0]["instances"]
    for item, value in current_state.items():
        value["forward_velocity"] = (0.0, 0.0)

    # NOTE (JP): adding calculation of acceleration here for the meantime.
    calc_acceleration(state_action_history, velocity_adjustment_list)


def calc_acceleration(state_action_history, velocity_adjustment_list):
    """Add back and forward acceleration to objects in State action history (SAH).

    For an object at a given timestep t, the forward acceleration is velocity_change(t, t+1)/time, and the back
    velocity is velocity_change(t-1, t)/time.

    Args:
        state_action_history (list): contains steps that describe the state of objects and environment.
        velocity_adjustment_list (dict): list of objects that were reflected at every timestep.
    """
    # Window so that we dont compute intertemp_properties for every timestep
    WINDOW_SIZE = 10
    num_timesteps = len(state_action_history)
    timesteps = [s["timestep"] for s, _ in state_action_history]
    first_timestep = min(timesteps)

    # Edge Case: the back acceleration for the first two timestep is undefined
    current_state = state_action_history[0][0]["instances"]
    for item, value in current_state.items():
        value["back_acceleration"] = (0.0, 0.0)

    for state, action in state_action_history[-(WINDOW_SIZE + 1):-1]:
        timestep = state["timestep"]
        idx = timestep - first_timestep
        last_state = (state_action_history[idx - 1][0]["instances"] if idx - 1 > 0 else {})
        current_state = state_action_history[idx][0]["instances"]
        next_state = state_action_history[idx + 1][0]["instances"]

        # grab each item ID and the object (a dictionary datastructure)
        for item, value in current_state.items():

            # if item is in the adjustment list, set velocities to past value
            if velocity_adjustment_list is not None and item in velocity_adjustment_list[timestep]:
                value["forward_acceleration"] = last_state[item]["forward_acceleration"]

            # if item is reflected in next state, calculate and update forward velocity
            elif item in next_state:
                old_position = current_state[item]["back_velocity"]
                new_position = next_state[item]["back_velocity"]
                velocity = (
                    (new_position[0] - old_position[0]) / TIMESTEP_LENGTH,
                    (new_position[1] - old_position[1]) / TIMESTEP_LENGTH,
                )
                current_state[item]["forward_acceleration"] = velocity

            # if item is not reflected in next state, set forward velocity to 0
            else:
                current_state[item]["forward_acceleration"] = (0.0, 0.0)

            # update back velocities accordingly (if item doesn't exist in previous state, set to 0)
            if item in next_state:
                next_state[item]["back_acceleration"] = value["forward_acceleration"]
            if item not in last_state:
                value["back_acceleration"] = (0.0, 0.0)

    # Edge Case: the forward velocity for the last timestep is undefined
    current_state = state_action_history[num_timesteps - 1][0]["instances"]
    for item, value in current_state.items():
        value["forward_acceleration"] = (0.0, 0.0)

def calc_intertemp_properties_last_state(state_action_history, velocity_adjustment_list=None):
    """
    Given a state action history, calculate and update the objects' forward and back velocities AND Accelerations.
    ONLY FOR THE LAST TIMESTEP IN THE SAH

    -----
    NOTE: Updates the state_action_history in place, no return value. We set forward and back velocities for LAST
    timestep
    """
    # num_timesteps = len(state_action_history)
    # timesteps = [s["timestep"] for s, _ in state_action_history]
    # first_timestep = min(timesteps)
    # last_timestep = max(timesteps)

    # Edge Case: Only one state in SAH. Set back and forward velocity and acceleration to 0
    # TODO: Consider empty SAH
    if len(state_action_history) == 1:
        current_state = state_action_history[0][0]["instances"]
        for item, value in current_state.items():
            value["back_velocity"] = (0.0, 0.0)
            value["forward_velocity"] = (0.0, 0.0)
            value["back_acceleration"] = (0.0, 0.0)
            value["forward_acceleration"] = (0.0, 0.0)

    # Calc backward velocity for last state in SAH AND calc fwrd velocity for penultimate step
    else:
        last_state, last_action = state_action_history[-1]
        last_state_instances = last_state["instances"]

        penultimate_state, penultimate_action = state_action_history[-2]
        penultimate_state_instances = penultimate_state["instances"]

        timestep = last_state["timestep"]
        # last_state = (state_action_history[idx - 1][0]["instances"] if idx - 1 > 0 else {})
        # current_state = state_action_history[idx][0]["instances"]
        # next_state = state_action_history[idx + 1][0]["instances"]

        # grab each item ID and the object (a dictionary datastructure) of last state
        for item, value in last_state_instances.items():

            # if item is in the adjustment list, set velocities to past value
            # NOTE Watch impact on this with new SAH!
            if velocity_adjustment_list != None and item in velocity_adjustment_list[timestep] and item in penultimate_state_instances and len(state_action_history) > 2:
                penultimate_state_instances[item]["forward_velocity"] = (
                    state_action_history[-3]["instances"][item]["forward_velocity"]
                )
                penultimate_state_instances[item]["forward_acceleration"] = (
                    state_action_history[-3]["instances"][item]["forward_acceleration"]
                )

            # if item is reflected in penultimate state, calculate and update forward
            # velocity in penultimate step and the back velocity in last state (should be the same)
            elif item in penultimate_state_instances:
                old_position = penultimate_state_instances[item]["position"]
                new_position = last_state_instances[item]["position"]
                velocity = (
                    (new_position[0] - old_position[0]) / TIMESTEP_LENGTH,
                    (new_position[1] - old_position[1]) / TIMESTEP_LENGTH,
                )
                penultimate_state_instances[item]["forward_velocity"] = velocity
                last_state_instances[item]["back_velocity"] = velocity

                old_position = penultimate_state_instances[item]["back_velocity"]
                new_position = last_state_instances[item]["back_velocity"]
                acceleration = (
                    (new_position[0] - old_position[0]) / TIMESTEP_LENGTH,
                    (new_position[1] - old_position[1]) / TIMESTEP_LENGTH,
                )
                penultimate_state_instances[item]["forward_acceleration"] = acceleration
                last_state_instances[item]["back_acceleration"] = acceleration

            # set forward velocity and accel of last states to 0

            last_state_instances[item]["forward_velocity"] = (0.0, 0.0)
            last_state_instances[item]["forward_acceleration"] = (0.0, 0.0)

            # Adjust forward values if item in last state is in the velocity adjustment list
            if velocity_adjustment_list != None and item in velocity_adjustment_list[timestep] and item in penultimate_state_instances:
                value["forward_velocity"] = penultimate_state_instances[item]["forward_velocity"]
                value["forward_acceleration"] = penultimate_state_instances[item]["forward_acceleration"]

            # if item doesn't exist in penultimate state, set back velocity in last state to 0)
            if item not in penultimate_state_instances:
                last_state_instances[item]["back_velocity"] = (0.0, 0.0)
                last_state_instances[item]["back_acceleration"] = (0.0, 0.0)




    # NOTE (JP): adding calculation of acceleration here for the meantime.
    # NOTE (ALF)  No need to calc acceleration as it was included in this function
    # calc_acceleration(state_action_history, velocity_adjustment_list)





# Deprecated
# -----

def conduct_inference(state_action_history):
    """NOTE(JP): Looks like this is DEPRECATED version of inference. Before ModelLearner was created.

    Entry-point into detection inference module. Given a state action history, outputs a
    mapping of the inferred (condition->effect) rule pairings.
    """

    # initialize empty rule theory
    th = Rules_Theory()

    # calculate forward and backward velocities
    calc_intertemp_properties(state_action_history)

    # run condition and effect detectors on the state action history
    detected_conditions = analyze_state_action_history_conditions(state_action_history)
    detected_effects, velocity_adjustment_list = analyze_state_action_history_effects(
        state_action_history
    )

    # update velocities and detected output given any velocity adjustments (from Teleport, for example)
    calc_intertemp_properties(state_action_history, velocity_adjustment_list)
    detected_conditions = analyze_state_action_history_conditions(state_action_history)
    detected_effects, velocity_adjustment_list = analyze_state_action_history_effects(
        state_action_history
    )

    # update rules theory datastructures to reflect detected conditions and effects
    for timestep in range(len(state_action_history) - 1):
        th.update_timestep(
            timestep, detected_conditions[timestep], detected_effects[timestep]
        )

    # generate the theory
    inferred_theory = th.generate_theory()

    logging.info("INFERRED THEORY:")

    for item in inferred_theory:
        logging.info(item)

    return inferred_theory, th