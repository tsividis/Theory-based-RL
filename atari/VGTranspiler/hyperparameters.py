"""
hyperparameters
-----
Helper sets that are consolidated within larger sets sets
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third party
from absl import flags

FLAGS = flags.FLAGS

#####################
#                   #
#    Parameters     #
#                   #
#####################

# Experiment config
# ---

EXPERIMENT_PARAMS = {
    0: {
        "movie_creation_frequency": 200,
    }
}


# Perception
# ---

PERCEPTION_PARAMS = {
    0: {
        # TODO(JP): We should have parameters here.
        # "use_ram": FLAG.ram,
    }
}

STATE_ACTION_HISTORY_PARAMS = {
    0: {
        "TRAJECTORY_UPDATE_WINDOW": 5,
        "CONDITIONS_EFFECTS_UPDATE_WINDOW": 15,
    }
}

INTERPOLATION_PARAMS = {
    0: {
        "frame_window": 60,
        "extrapolation_max_steps": 20,
        "interpolation_max_steps": 5,
    }
}

OBJECT_PARSER_PARAMS = {
    0: {
        "gap": 6,
        "position_near_agent_threshold": 75,
        "ball_bbox_width_threshold": 4,
        "bullet_bbox_width_threshold": 1,
    }
}

METAPERCEPTION_PARAMS = {
    0: {
        "object_omit_count_threshold": 25,
    }
}


# Inference
# ---

"""
Property detector params

    recalculate_steps(int): Number of steps to run the property detector procedure.
    effective_evidence_window(int): Number of steps to consider the evidence effective.
    min_new_effective_evidence(int): Minimum number of steps of new effective evidence,
        to consider running CS for a class.
    experience_replay_window_size(int): Number of steps to use for experience replay.
"""

PROPERTY_DETECTOR_PARAMS = {
    0: {
        "recalculate_steps": 100,
        "effective_evidence_window": 500,
        "min_new_effective_evidence" : 50,
        "experience_replay_window_size": 15,
    }
}


"""
Model learner params

    recalculate_steps(int): Number of steps to run the property detector procedure.
    timesteps_explained_by_combination_of_rules_threshold(float):
        Threshold for the number of timesteps explained by a combination of rules.
    set_overlap_cutoff(float): Threshold for the set overlap.
    condition_false_negative_rates(float): False negative rate for the condition.
    condition_false_positive_rates(float): False positive rate for the condition.
    effect_false_negative_rates(float): False negative rate for the effect.
    effect_false_positive_rates(float): False positive rate for the effect.
    max_grouping_length(int): Maximum grouping length for events.
    max_grouping_distance(int): Maximum grouping distance for events.
    EFFECT_OCCURRENCE_RANGE(int): Range of effect occurrence.
    NEW_EPISODE_INFERENCE_COOLDOWN(int): Number of steps to wait before running inference.
    range_prior(float): Prior probability of the range.
    prior_weight(float): Weight of the prior probability.
    minimum_rule_score(float): Minimum score for a rule to be considered.
    added_explanation_threshold(float): Threshold for the added explanation.
"""

MODEL_LEARNER_PARAMS = {
    0: {
        "recalculate_steps": 30, #change name
        "timesteps_explained_by_combination_of_rules_threshold": 0.8,
        "max_grouping_length": 15,
        "max_grouping_distance": 1,
        "EFFECT_OCCURRENCE_RANGE": 4,
        "NEW_EPISODE_INFERENCE_COOLDOWN": 20,
        "range_prior": 0.9,
        "prior_weight": 0.8,
        "minimum_rule_score": 0.1,
        "added_explanation_threshold": 0.2, #change name
    }
}


# Planner
# ---

"""
Heuristic Weights
-
Relative weights for reward heuristics.

    object_count_subgoal(int):
    curiosity_subgoal(int):
    goal_gradient(int):
    curiosity_goal_gradient(int):
    rollout(int):
    desire_to_live(int):
    environment_reward(int):
    unknown_effect(int):
"""

HEURISTIC_WEIGHTS = {
    0: {
        "object_count_subgoal": 10000,
        "curiosity_subgoal": 100000,
        "hyperaggression_subgoal": 10000,
        "goal_gradient": 100,
        "curiosity_goal_gradient": 100,
        "rollout": 1,
        "desire_to_live": 100000,
        "environment_reward": 10000,
        "unknown_effect": 10000, 
    }
}


"""
Heuristic params
-
Parameters that are used to modify the search procedure and heuristics.

    search(str): The search procedure to use. We are currently using hybrid which is a
        combination of breadth-first and best-first search. We do Breadth-first search
        first until we've reached depth 3 in the search tree. Then we do best-first search.
    only_leaf_selection(bool): Whether to only select leaf nodes in the search tree.
    aggregate_path_in_node_value(bool): Whether to aggregate through an average the reward
        along a leaf node's path.
    hyperaggressive_mode(bool): Whether to use the hyperaggressive mode. This mode will
        incentivize to shoot things we can kill 50% of the time.
        TODO(JP): move 50% of the time parameter here.
    num_rollouts (int): The number of rollouts to use in the rollout heuristic.
    rollout_depth (int): The depth to roll out to.
    rollout_discount_factor (float): The discount factor to use in the rollout heuristic.
    subgoal_value (int): The constant of getting closer to the subgoal count of interest.
    goal_gradient_win_class_mod (int): The modifier to use for the goal gradient of
        winning classes.
    goal_gradient_loss_class_mod (int): The modifier to use for the goal gradient of
        losing classes.
    goal_gradient_unpredictable_class_mod (int): The modifier to use for the goal gradient
        of unpredictable classes.
"""

HEURISTIC_PARAMS = {
    0: {
        "search": "hybrid",
        "only_leaf_selection": True,
        "aggregate_path_in_node_value": True,
        "hyperaggressive_mode": True,

        # rollout
        "num_rollouts": 1,
        "rollout_depth": 6,
        "rollout_discount_factor": 1,

        # heuristic modifiers
        "goal_gradient_win_class_mod": 100,
        "goal_gradient_loss_class_mod": -10,
    }
}

# It is called but not sure it is used.


# Metacontroller
# ---

"""
Metacontroller params

    budget (int): The number of node expansions allowed during the search. The number of
        nodes evaluated is calculated as budget * 7 (7 is the number of available actions).
    search_max_depth (str): The maximum depth of the search. I practice this depth is
        multiplied by 15 frames to get the max number of frames we can look ahead.
    FRAMES_PER_ACTION (int): The number of frames between action decision points for EMPA.
    ACTION_HOLD_STEPS (list): an action is defined by (key_pressed, hold_steps) where hold
        steps is the number of frames to hold the key pressed. We could either do a short
        press that consists of holding action for 4 steps or a long press that consists of
        holding action for 15 steps.
    num_required_subgoals (int): The number of subgoals required to stop planning.
    unreached_subgoals_threshold (int): The number of subgoals that must be unreached
        before we activate the requirement of more than 1 subgoal to stop planning. I think
        this is always active so it's irrelevant.
"""

METACONTROLLER_PARAMS = {
    0: {
        "budget": 100,
        "search_max_depth": 12,
        "FRAMES_PER_ACTION": 15,
        "ACTION_HOLD_STEPS": 4, # [4, 15]
        "num_required_subgoals": 30,
    }
}


"""
Consistency parameters
-

    CONSISTENCY_THRESHOLD (int): Threshold used to determine if we are going to
        filter a class for controller search. We only run CS on a class that has an
        error higher than this threshold.
    EVENT_THRESHOLD (dict): Threshold used to determine if we are going replan. We replan
        whenever the number of observations of an event a is higher than its threshold.
    EVENT_THRESHOLD.appearance (int): Threshold for new objects on the screen after which
        we replan.
    EVENT_THRESHOLD.disappearance (int): Threshold for missing objects on the screen
        after which we replan.

    DISTANCE_THRESHOLD:
        Threshold for positional error for class categorize that trigger replanning.

    MISSING_COLISSION_COUNT_THRESHOLD (int): Threshold for the number of missing curiosity
        collisions that we thought were going to happen but didn't actually happen. Whenever
        we have more than this number of missing collisions we discard the curiosity pair.
"""

CONSISTENCY_PARAMS = {

    0: {
        # class filtering CS
        "CONSISTENCY_THRESHOLD": 2.0,

        # replanning
        "EVENT_THRESHOLDS": {
            "appearance": 1,
            "disappearance": 3,
        },
        # replanning
        "DISTANCE_THRESHOLD": {
            "player": 2,
            "dangerous_classes": 5,
            "things_we_shoot": 5,
            "moving_classes": 5,
            "other": 100,
        },
        # Curiosity discarding
        "MISSING_COLISSION_COUNT_THRESHOLD": 3, # EXPERIMENT -> 2
    }
}
