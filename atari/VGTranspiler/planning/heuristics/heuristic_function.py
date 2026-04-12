"""
heuristic_function.py
----------
This function manages the use and importance of different types of heuristics in any
given game.

Types of heuristics:
(1) object_count_subgoal:
(2) curiosity_subgoal:
(3) goal_gradient:
(4) curiosity_goal_gradient:
(5) grid:
(6) curiosiy: TODO
(7) rollout:
(8) future_prediction:
(9) desire_to_win:
(10) desire_to_live: Trumps all others -- imagined states that some heuristics think are a win an dothers think are a loss are trumped by loss.

HeuristicsFunction is initialized with `heuristic_weights` that has information about the
configuration of evaluating the general heuristic. This information includes whether a
specific heuristic is used as well as the importance denoted by the weight associated to
it in the computation.

heuristic_value = (h1 x w1) + (h2 x w2) + ... + (h5 x w5)

This class instantiates an object, for every type of heuristic, that will handle the
computation of the its value according to the current state, theory and hypothesized
conditions.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import json
import math

# Third party
from absl import logging
from absl import flags
from IPython import embed
import numpy as np
from pprint import pprint

# Local
from grid import Grid
from goal_gradient import GoalGradient
from curiosity_goal_gradient import CuriosityGoalGradient
from object_count_subgoal import ObjectCountSubgoal
from curiosity_subgoal import CuriositySubgoal
from hyperaggression_subgoal import HyperaggressionSubgoal
from rollout import Rollout
from future_prediction import FuturePrediction, check_poi_conditions
from object_position_prediction import ObjectPositionPrediction
from object_of_interest import ObjectOfInterest
from environment_reward import EnvironmentReward
from desire_to_win import DesireToWin
from desire_to_live import DesireToLive
from unknown_effect import UnknownEffect
from game_description_analysis import (
    instance_count_params,
    interaction_params,
    reward_interaction_params,
    subgoal_gradient,
    player_collision_params,
    player_emit_params,
    unpredictable_classes,
    dangerous_classes
)

FLAGS = flags.FLAGS

#####################
#                   #
#     Constants     #
#                   #
#####################

heuristic_names_to_functions = {
    "object_count_subgoal": ObjectCountSubgoal,
    "curiosity_subgoal": CuriositySubgoal,
    "hyperaggression_subgoal": HyperaggressionSubgoal,
    "goal_gradient": GoalGradient,
    "curiosity_goal_gradient": CuriosityGoalGradient,
    "grid": Grid,
    "rollout": Rollout,
    #"future_prediction": FuturePrediction,
    "desire_to_win": DesireToWin,
    "desire_to_live": DesireToLive,
    "environment_reward": EnvironmentReward,
    "object_of_interest": ObjectOfInterest,
    "unknown_effect": UnknownEffect,
}


#####################
#                   #
# HeuristicFunction #
#                   #
#####################


class HeuristicFunction(object):
    """
    A class that computes random game rollouts for state heuristic evaluation.

    Attributes:
        theory: current description of game computed in inference.
        theory_desc: dict with description of game.
        scene: game simulator.
        ACTION_LIMIT: control actions per frame. Defined in agent level.
        heuristic_params: useful information for computing heuristic.
        heuristic_weights: weights that desscribes importance of each heuristic state
            evaluation.
        heuristics: dict that contains heuristic object as key and associated weight as
            value.

    Public functions:
        initialize_heuristic_objects: Creates a dict with heuristic objects and associated weight as values.
        populate_heuristic_parameters:
        __call__: Computed weighted sum of heuristics.

    """

    def __init__(self, theory, heuristic_weights, heuristic_params, ACTION_LIMIT, object_classes):
        self.theory = theory
        self.theory_desc = theory.game_desc
        self.scene = theory.scene
        self.ACTION_LIMIT = heuristic_params["ACTION_LIMIT"]
        self.zone_of_control = set()
        self.heuristics = {}
        self.heuristic_weights = heuristic_weights
        self.heuristic_params = heuristic_params
        self.initialize_curiosity_params()

        self.populate_heuristic_parameters(object_classes)
        self.init_zone_of_control = (
            True  # flag that indicates that zone_of_control should be updated.
        )
        self.grid = None
        self.poi_steps = 10
        self.zone_of_control_budget = 200
        self.positions_of_interest = set()
        self.ball_positions = []
        self.object_classes = {}
        self.classes_of_interest = set()

    def __call__(self, state, in_rollout=False, classes_of_interest=[]):
        """Compute weighted sum of heuristics.

        Args:
            state: description of game state.
            in_rollout: True, when state valuation is being done inside rollout. False
                when done function call is done at planner level.
        Returns:
            win: True, for subgoal reached. False, otherwise.
            total_value: rollout value.

        ----------
        NOTE: currently rollout is not active.
        NOTE: we could potentially return only one dict variable.
        """
        val_dict = {}
        total_heuristic_value = 0.0
        heuristic_win = False
        heuristic_win_in_state = False
        heuristic_loss = False
        heuristic_loss_in_state = False

        # NOTE(JP): testing whether there was a bug.
        # if len(self.heuristics.keys()) < 9:
        #     logging.info("ERROR in heuristics")
        #     logging.info("heuristics: {}".format(self.heuristics.keys()))

        for heuristic, heuristic_weight in self.heuristics.items():
            heuristic_value = 0.0
            heuristic_win = False
            subgoals_reached = []
            heuristic_loss = False

            if in_rollout and heuristic.name in ["rollout", "future_prediction"]:
                continue

            if heuristic.name in ["rollout"]:
                heuristic_win, heuristic_value, _val_dict = heuristic(state)
                subgoals_reached = [(k, v) for k, v in _val_dict.iteritems() if v[0]]

            elif in_rollout and heuristic.name in ["curiosity_subgoal", "hyperaggression_subgoal"]:
                rules = self.theory_desc["descriptions"]["rules"]
                heuristic_win, heuristic_value, _val_dict = heuristic(state, classes_of_interest, rules)

            elif in_rollout and heuristic.name == "environment_reward":
                rules = self.theory_desc["descriptions"]["rules"]
                heuristic_win, heuristic_value, subgoals_reached, heuristic_loss = heuristic(state, classes_of_interest, rules)

            elif heuristic.name in ["desire_to_live", "unknown_effect", "environment_reward"]:
                heuristic_win, heuristic_value, subgoals_reached, heuristic_loss = heuristic(state)

            elif heuristic.name in [
                "environment_reward", "curiosity_subgoal",  "hyperaggression_subgoal",
                "future_prediction", "object_count_subgoal", "desire_to_win"
            ]:
                heuristic_win, heuristic_value, subgoals_reached = heuristic(state)

            else:
                #TODO(JP): which heuristics are actually triggered by this?
                subgoals_reached = []
                heuristic_win, heuristic_value = heuristic(state)

            heuristic_win_in_state |= heuristic_win
            heuristic_loss_in_state |= heuristic_loss
            val_dict[heuristic.name] = (
                heuristic_win,
                heuristic_value * heuristic_weight,
                subgoals_reached
            )
            total_heuristic_value += heuristic_value * heuristic_weight

        # Overide winning condition when loss condition is found
        heuristic_win_in_state &= not heuristic_loss_in_state

        # NOTE(JP): testing whether there was a bug.
        # if len(val_dict.keys()) < 9 and not in_rollout:
        #     logging.info(val_dict)

        return heuristic_win_in_state, total_heuristic_value, val_dict, heuristic_loss_in_state

    def set_positions_of_interest(self, positions_of_interest):
        self.positions_of_interest = positions_of_interest

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    def initialize_curiosity_params(self):
        """Initialize curiosity heuristic params."""
        self.heuristic_params["curiosity_class_pairs"] = []
        self.heuristic_params["curiosity_termination_goals"] = []
        self.heuristic_params["curiosity_termination_class_pairs"] = []
        self.heuristic_params["hyperaggressive_curiosity_termination_goals"] = []
        self.heuristic_params["hyperaggressive_curiosity_termination_class_pairs"] = []

    def update(self, theory, state, heuristic_weights, heuristic_params):
        """
        Update heuristic object before planning episode.

        Args:
            theory: current description of game computed in inference.
            state: description of game state.
            heuristic_params: useful information for computing heuristic.
            heuristic_weights: weights that desscribes importance of each heuristic state
                evaluation.
        """
        self.theory = theory
        self.theory_desc = theory.game_desc
        self.theory._scene = None
        self.scene = self.theory.scene
        self.scene.set_state(state, create_mode=True)
        self.heuristic_weights = heuristic_weights
        self.heuristic_params = heuristic_params
        self.heuristics = {}  # NOTE: Clean heuristics
        self.populate_heuristic_parameters(self.object_classes)
        self.initialize_heuristic_objects()
        self.update_classes_of_interest(self.object_classes)

        # HACK(JP): Turned off temporarily
        # update zone of control
        ball_class = self.object_classes['ball_class'][0] if 'ball_class' in self.object_classes else None
        if check_poi_conditions(self.heuristic_params) and self.init_zone_of_control and ball_class:
            self.update_zone_of_control(state, self.zone_of_control_budget)
            self.update_ball_positions(state, self.poi_steps, ball_class)

        self.init_zone_of_control = False

        # update position's of interest
        for heuristic, heuristic_weight in self.heuristics.items():
            if heuristic.name == "future_prediction":
                heuristic.positions_of_interest = set()  # TODO: handle internally
                heuristic.update_positions_of_interest(
                    state,
                    self.poi_steps,
                    heuristic.objects_whose_trajectories_we_affect, # TODO(JP): this should potentially use the object parser.
                )

    def internal_update(self, state):
        """Update internal tracked values everytime we expand a node."""
        for heuristic, heuristic_weight in self.heuristics.items():
            if heuristic.name == "grid":
                heuristic.update_grid(state)

    def update_classes_of_interest(self, object_classes):
        concepts_of_interest = ["agent_class", "bullet_class", "ball_class"]
        self.classes_of_interest = set()
        for concept_name, info in object_classes.iteritems():
            if concept_name == "agent_class":
                self.classes_of_interest.add(info)
            else:
                self.classes_of_interest.add(info[0])

    def initialize_heuristic_objects(self):
        """Creates a dict with heuristic objects and associated weight as values.

        -----
            Typical output dict example:

            self.heuristics = {
                ObjectCountSubgoal_class_object: heuristic_weight,
                GoalGradient_class_object: heuristic_weight,
                Grid_class_object: heuristic_weight,
                Rollout_class_object: heuristic_weight,
                etc.
            }
        """

        for heuristic_name, heuristic_weight in self.heuristic_weights.items():
            # if heuristic_name == "grid":
            #     self._manage_grid(heuristic_name, heuristic_weight)
            #     continue

            obj = heuristic_names_to_functions[heuristic_name](
                heuristic_name, self.heuristic_params
            )
            self.heuristics[obj] = heuristic_weight

    def _manage_grid(self, heuristic_name, heuristic_weight):
        """Restores grid if there exist one from previous planning episode."""
        # restore previous grid
        if self.grid != None:
            self.heuristics[self.grid] = heuristic_weight
        # new grid
        else:
            obj = heuristic_names_to_functions[heuristic_name](
                heuristic_name, self.heuristic_params
            )
            self.heuristics[obj] = heuristic_weight
            if heuristic_name == "grid":
                self.grid = obj

    def populate_heuristic_parameters(self, object_classes):
        """Populate heruristic_params.

        Elements of heuristic params and their description.

        General:
            initial_state: initial state used as reference state.
            HeuristicFunction: object that contains relevant information for heuristic
                computations.
        Parsed
            win_associated_subgoal_classes: XXX
            loss_associated_subgoal_classes: XXX
            win_associated_goal_gradient_classes: XXX
            loss_associated_goal_gradient_classes: XXX

        ----------
        TODO: Fill missing descriptions in docstring.
        """
        self.heuristic_params["initial_state"] = self.scene.get_state()

        self.heuristic_params["projectiles_shot_by_player"] = player_emit_params(
            self.theory_desc
        )

        self.heuristic_params["win_associated_subgoal_classes"] = instance_count_params(
            self.theory_desc, termination_condition="WinGame"
        )

        self.heuristic_params[
            "loss_associated_subgoal_classes"
        ] = instance_count_params(self.theory_desc, termination_condition="LoseGame")

        self.heuristic_params["win_associated_goal_gradient_classes"] = [
            pair
            for pair in interaction_params(self.theory_desc) + subgoal_gradient(self.theory_desc) + reward_interaction_params(self.theory_desc, "Reward")
            if not any(
                [
                    projectile in pair
                    for projectile in self.heuristic_params[
                        "projectiles_shot_by_player"
                    ]
                ]
            )
        ]

        self.heuristic_params[
            "loss_associated_goal_gradient_classes"
        ] = interaction_params(
            self.theory_desc, termination_condition="LoseGame"
        ) + subgoal_gradient(
            self.theory_desc, termination_condition="LoseGame"
        ) + dangerous_classes(self.theory_desc)

        self.heuristic_params["unpredictable_goal_gradient_classes"] = set(
            [("Player", i) for i in unpredictable_classes(self.theory_desc)]
        ).intersection(self.heuristic_params["loss_associated_goal_gradient_classes"])

        self.heuristic_params[
            "objects_whose_trajectories_we_affect"
        ] = player_collision_params(self.theory_desc)
        if FLAGS.game_name == "Pong":
            ball_class = "7"
            if ball_class not in self.heuristic_params["objects_whose_trajectories_we_affect"]:
                self.heuristic_params["objects_whose_trajectories_we_affect"].append(ball_class)
        elif FLAGS.game_name == "Breakout":
            ball_class = "12"
            if ball_class not in self.heuristic_params["objects_whose_trajectories_we_affect"]:
                self.heuristic_params["objects_whose_trajectories_we_affect"].append(ball_class)

        self.heuristic_params[
            "dangerous_classes"
        ] = dangerous_classes(self.theory_desc)
        self.heuristic_params[
            "player_classes"
        ] = object_classes['agent_class'] if 'agent_class' in object_classes else None

        # self.heuristic_params["color2classes"] = color2classes(
        #     self.theory_desc["descriptions"]["classes"]
        # )

        self.heuristic_params["HeuristicFunction"] = self

    def update_zone_of_control(self, state, budget):
        """Update zone_of_control

        Args:
            state: description of game state.
            budget: Node expansion budget.
        """
        logging.info("/" * 50)
        logging.info(" " * 15 + "UPDATE ZONE OF CONTROL")
        logging.info("/" * 50)
        self.zone_of_control = set()

        for heuristic, heuristic_weight in self.heuristics.items():
            if heuristic.name == "future_prediction":
                self.zone_of_control.update(
                    heuristic.get_zone_of_control(state, budget)
                )

    def update_ball_positions(self, state, budget, ball_class):
        """Update the predicted trajectory of the ball.
        """
        logging.info("/" * 50)
        logging.info(" " * 15 + "UPDATE BALL POSITIONS")
        logging.info("/" * 50)
        self.ball_positions = []

        for heuristic, heuristic_weight in self.heuristics.items():
            if heuristic.name == "future_prediction":
                self.ball_positions = heuristic.get_ball_positions(
                    state, budget, ball_class)

    def get_zone_of_control(self):
        return self.zone_of_control

    def get_ball_positions(self):
        return self.ball_positions
