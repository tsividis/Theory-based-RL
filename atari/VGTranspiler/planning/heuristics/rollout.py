"""
rollout.py
----------
Evaluate state according to random Rollout.

TODO: change variable name: heuristic_thinks_is_win -> win.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import namedtuple, deque, defaultdict
import copy
from copy import deepcopy, copy
import random
import os

# Third party
from absl import logging
from absl import flags
FLAGS = flags.FLAGS
from IPython import embed
import numpy as np
from tqdm import tqdm

# Local
# from ..color2class import update_state_names
from grid import Grid
from goal_gradient import GoalGradient
from helpers import Helpers as _Helpers
HELPERS = _Helpers()
from inference.theory import Theory
from ..node import Node, encode_node, decode_node
from make_movie import make_movie_from_frames
from game_description_analysis import instance_count_params, interaction_params, subgoal_gradient
from vgengine.systems import control

#####################
#                   #
#      rollout      #
#                   #
#####################


class Rollout:
    """
    A class that computes random game rollouts for state heuristic evaluation.

    Attributes:
        name: name of heuristic in this case "rollout".
        heuristic_params: useful information for computing heuristic.
        HeuristicFunction: HeuristicFunction object used to evaluate states in rollout.
        num_rollouts: number of random rollouts to perform in single state evaluation.
        depth: depth of the rollouts. Number of steps of random actions in rollout.
        discount_factor: discounting factor for present valuation of rewards.
        projectiles_shot_by_player: classes of objects "shot" by player.
        objects_whose_trajectories_we_affect: classes of objects that I can interact with.
        ACTION_LIMIT: control actions per frame. Defined in agent level.
        theory: current description of game computed in inference.
        scene: game simulator.
        AVAILABLE_ACTIONS: Availale action for particular game.
        color2classes: object for interpreting color of objects as class names.
        objects: objects that have been seen in during the game.
        positions_of_interest:

    Public functions:
        __call__: Compute heuristic value for state using rollout.
        should_we_run_rollout: Decide whether to do rollout.
        should_we_end_rollout: Decide whether to end rollout.
        rollout: Compute N rollouts from current state and return average value.
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.heuristic_params = heuristic_params
        self.HeuristicFunction = heuristic_params["HeuristicFunction"]
        self.num_rollouts = heuristic_params["num_rollouts"]
        self.depth = heuristic_params["rollout_depth"]
        self.discount_factor = heuristic_params["rollout_discount_factor"]
        self.projectiles_shot_by_player = heuristic_params["projectiles_shot_by_player"]
        self.objects_whose_trajectories_we_affect = heuristic_params[
            "objects_whose_trajectories_we_affect"
        ]
        self.curiosity_class_pairs = heuristic_params["curiosity_class_pairs"]
        self.ACTION_LIMIT = heuristic_params["ACTION_LIMIT"]
        self.ACTION_HOLD_STEPS = heuristic_params["ACTION_HOLD_STEPS"]
        self.theory = self.HeuristicFunction.theory
        self.scene = self.HeuristicFunction.scene
        self.AVAILABLE_ACTIONS = heuristic_params["AVAILABLE_ACTIONS"]
        # self.color2classes = heuristic_params["color2classes"]
        self.make_movie = False  # XXX: Do we ever want to record rollouts?

    def __call__(self, state):
        """Compute heuristic value for state using rollout.

        Main function that controls execution of rollout for evaluating state according
        to a random rollout. First, check that whether a state satisfies conditions for
        rollout. If so, perform a rollout of certain depth. Return bool value that
        indicates whether the rollout reached a subgoal, as well as average reward.

        Args:
            state: description of game state.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value: average value for rollout.
        """
        objects_of_interest = (
            self.objects_whose_trajectories_we_affect + self.projectiles_shot_by_player
        )

        class_pairs_of_interest = [
            pair
            for pair in self.curiosity_class_pairs
            if any(
                [projectile in pair for projectile in self.projectiles_shot_by_player]
            )
        ]
        run_rollout, ids_and_class_of_interest = self.should_we_run_rollout(state)
        if run_rollout:
            logging.info("Execute Rollout")
            info = self.rollout(
                state,
                self.num_rollouts,
                self.depth,
                ids_and_class_of_interest,
                class_pairs_of_interest,
            )
            heuristic_thinks_is_win = info["heuristic_thinks_is_win"]
            val = info["rollout_value"]
            val_dict = info["val_dict"]
            return heuristic_thinks_is_win, val, val_dict
        else:
            return False, 0, {}

    def should_we_run_rollout(self, state):
        """Decide whether to do rollout.

        Determine if state satisfies conditions for evaluating it using a rollout. The
        conditions are:
            1. Check if there are things we can shoot and in previous action we
               shot one.
            2. Verify properties of projectile: age, ...

        Args:
            state: description of game state.

        Returns:
            True, for doing Rollout. False otherwise.
        """
        MAX_PROJECTILE_AGE = 20
        shooting_key = [control.Keyboard.K_SPACE]
        last_action_was_shooting = state["action"] in shooting_key
        flag = False
        ids_and_class_of_interest = []

        if last_action_was_shooting:
            pass

        if self.projectiles_shot_by_player:
            for projectile_class_name in self.projectiles_shot_by_player:
                instances = get_instances_in_state(state, projectile_class_name)
                for key, projectile in instances.iteritems():
                    if last_action_was_shooting: # and key > 1000:
                        if projectile["age"] <= MAX_PROJECTILE_AGE:
                            ids_and_class_of_interest.append((key, projectile_class_name))
                            flag = True
        return flag, ids_and_class_of_interest



    def rollout(
        self,
        state,
        num_rollouts,
        depth,
        ids_and_class_of_interest,
        class_pairs_of_interest,
        discount_factor=1,
    ):
        """Compute N rolloutts from current state and return average value.

        Update values (dict) with information from rollout.

        Args:
            state: description of game state.
            num_rollouts: number of random rollout to compute.
            depth: max number of steps to take in a rollout.
            ids_of_interest: List of objects of interest, which we can use to
                identify termination criteria for rollouts. (i.e. ['Ball', 'Player']
            discount_factor: discounting factor for future rewards.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value: average value for rollout.
        """

        for i in xrange(num_rollouts):
            info = self._rollout(
                deepcopy(state),
                depth,
                ids_and_class_of_interest,
                class_pairs_of_interest,
                discount_factor,
            )
            if info["loss"] == False:
                break
        return info

    def _rollout(
        self,
        state,
        depth,
        ids_and_class_of_interest,
        class_pairs_of_interest,
        discount_factor,
    ):
        """Perform single rollout.

        Compute a rollout consisting of the Player doing finite number (depth) of
        random actions. The rollout is terminated if at least one termination condition
        is met. Return a bool value that determines if a subgoal was reached and a dict
        with information regarding the rollout: states, values, plan, rollout_value and
        depth.

        Args:
            state: description of game state.
            depth: max number of steps to take in a rollout.
            ids_of_interest: List of object's id of interest, which we can use to
                identify termination criteria for rollouts. (i.e. ['Ball', 'Player']
            discount_factor: discounting factor for future rewards.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value: rollout value.

        ----------
        NOTE: For turning any of the stopping criteria OFF use a dict that has flags for
        each of the criteria then add an OR statement to the if. The oher option is to
        comment the condition.
        """
        info = {
            "values": [],
            "states": [],
            "plan": [],
            "loss": False,
        }

        object_stationary = False
        heuristic_thinks_is_win = False

        ids_of_interest = [x[0] for x in ids_and_class_of_interest]
        classes_of_interest = list(set([x[1] for x in ids_and_class_of_interest]))

        _, end_rollout = self.should_we_end_rollout(
                state,
                ids_of_interest,
                class_pairs_of_interest,
                heuristic_thinks_is_win
        )

        i = 0
        while i < depth and not end_rollout:
            actions = copy(self.AVAILABLE_ACTIONS)
            try:
                actions.remove(32)
            except:
                pass
            random_action = random.choice(actions)
            hold_action = random.sample([True, False], 1)

            state = self.scene.simulate(
                state=state,
                action=random_action,
                action_limit=self.ACTION_LIMIT,
                hold_action=hold_action,
                hold_limit=self.ACTION_HOLD_STEPS,
                record=self.make_movie,
                name=[FLAGS.game],
            )

            ## we're ignoring whether other heuristics think this is a win state
            _heuristic_thinks_is_win, val, val_dict, heuristic_loss = self.HeuristicFunction(
                state=state,
                in_rollout=True,
                classes_of_interest=classes_of_interest
            )

            # info["states"].append(state)
            # info["plan"].append(random_action)
            info["values"].append(val)
            info["loss"] = state["lost"] or heuristic_loss

            heuristic_thinks_is_win, end_rollout = self.should_we_end_rollout(
                state,
                ids_of_interest,
                class_pairs_of_interest,
                _heuristic_thinks_is_win
            )

            i += 1
            if heuristic_thinks_is_win:
                break

        # Compute over rollout information
        info["heuristic_thinks_is_win"] = heuristic_thinks_is_win
        info["rollout_value"] = val if heuristic_thinks_is_win else -2000
        info["depth"] = len(info["values"])
        info["val_dict"] = val_dict

        return info

    def should_we_end_rollout(
        self, state, ids_of_interest, class_pairs_of_interest, heuristic_thinks_is_win
    ):
        """Decide whether to end rollout.

        Check if any ending condition is met:
            1. game loss,
            2. state evaluation heuristic win
            3. any object of interest death,
            4. game win,
            4. object of interest is stationary, (Not implemented)
            X. node limit is reached (not verified in this function.)

        Args:
            state: description of game state.
            ids_of_interest: list of objects of interest, which we can use to
                identify termination criteria for rollouts (i.e. ['Ball', 'Player'].
        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            end_rollout:  True, for ending rollout. False, otherwise.

        ----------
        TODO: How to manage stationary object evaluation. Do we really need it?
        NOTE: we're in short-term mode and we've reached a subgoal involving an object
        of interest, etc.
        """
        # check if any instance of interest (missile recently shot) disappeared
        object_of_interest_disappeared = any(
            [
                id_of_interest not in state["instances"].keys()
                for id_of_interest in ids_of_interest
            ]
        )

        # Terminal state. Stop rollout
        if state["lost"]:
            return False, True

        # heuristic subgoal reached
        elif heuristic_thinks_is_win:
            return True, True

        # object of interest not in state
        elif object_of_interest_disappeared:
            return False, True

        # win game
        elif state["won"]:
            return True, True

        # Otherwise, continue rollout
        return False, False

    def deprecated_should_we_run_rollout(self, state):
        """Decide whether to do rollout.

        Determine if state satisfies conditions for evaluating it using a rollout. The
        conditions are:
            1. Check if there are things we can shoot and in previous action we
                shot one.
            2. Verify properties of projectile: age, ...

        Args:
            state: description of game state.

        Returns:
            True, for doing Rollout. False otherwise.
        """
        shooting_key = [control.Keyboard.K_SPACE]  # HACK
        last_action_was_shooting = state["last_action"] in shooting_key
        flag = False
        ids_of_interest = []

        if self.projectiles_shot_by_player:
            for projectile_type in self.projectiles_shot_by_player:
                key, projectile = HELPERS.get_object_of_interest(state, projectile_type)
                if (
                    last_action_was_shooting
                    and projectile is not None
                    and projectile["age"] < 7
                ):  # HACK: for aliens
                    ids_of_interest.append(key)
                    flag = True
        return flag, ids_of_interest

#####################
#                   #
#      Helpers      #
#                   #
#####################

def get_instances_in_state(state, name):
    return {k: v for k, v in state['instances'].items() if v['name'] == name}

def filter_actions(state, class_of_interest, AVAILABLE_ACTIONS, discrete_game, in_rollout=False):
    """Reduce the action space given that some conditions in the world are met.

    The idea is to constrain the action space of the agent if certain conditions in
    environment are met for certain games. This is expert knowledge that helps
    achieve a more efficient planning procedure for certain games.

        Games
        Breakout: When ball is going up do None action.
        Aliens:

    Args:
        state: current state.

    Return:
        change_actions: flag that indicates whether to change actions.
        _actions: new set of available actions for node expansion.
    ----------
    NOTE: are going to have acces to the name we are playing?
    NOTE: Add filters for different games.
    TODO: We need to stop hard coding.
    """
    # filters
    action_filter={
        0: [None,],
        1: [control.Keyboard.K_RIGHT,control.Keyboard.K_LEFT,None,],
        2: [control.Keyboard.K_UP,control.Keyboard.K_DOWN,None,],
    }

    if FLAGS.game_name in ['breakout', 'breakout3']:
        if in_rollout:
            return True,  action_filter[0]
        if self.not_worth_planning(
            state, class_of_interest, AVAILABLE_ACTIONS, discrete_game
        ):
            return True, action_filter[0]
        return True, action_filter[1]

    elif FLAGS.game_name in ['aliens']:
        if in_rollout:
            return True,  action_filter[1]


    # base case: no actions to change
    return False, None

def not_worth_planning(state, class_of_interest, AVAILABLE_ACTIONS, discrete_game):
    """Return True for doing plan. False otherwise.

    Check for 2 conditions:
        (1) Continous game.
        (2) object of interest is moving along the perpendicular axis to the
            player's control axis and towards the player.
    """
    # base case: this conditions are not aplicable to discrete games
    if discrete_game:
        return False
    # NOTE: PT1 check axis
    # define axis
    x_axis = {"actions": {control.Keyboard.K_RIGHT, control.Keyboard.K_LEFT},
                "active": False}
    y_axis = {"actions": {control.Keyboard.K_DOWN, control.Keyboard.K_UP},
                "active": False}

    # evaluate if axis is active
    if x_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
        x_axis["active"] = True
    if y_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
        y_axis["active"] = True

    player = self.get_instances_in_state(state, "Player").values()[0]

    # NOTE: PT2 moving along axis
    for elem in class_of_interest:
        instance = self.get_instances_in_state(state, elem).values()[0]

        if x_axis["active"]:
            if player["position"][1] - instance["position"][1] > 0:
                # positive means agent is on top of ball
                if instance['velocity'][1] <= 0:
                    return True
            elif player["position"][1] - instance["position"][1] != 0:
                # negative it means agent is below of ball
                if instance['velocity'][1] >= 0:
                    return True

        if y_axis["active"]:
            if player["position"][0] - instance["position"][0] > 0:
                # positive means its to the left
                if instance['velocity'][0] <= 0:
                    return True
            elif player["position"][0] - instance["position"][0] != 0:
                # negative it means it is to the right
                if instance['velocity'][0] >= 0:
                    return True

    return False
