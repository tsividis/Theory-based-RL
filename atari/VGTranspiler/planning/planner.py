"""
Planner
-----
A class that uses a VGDL Theory that describes a game to search for the plan
that maximizes a heuristic reward function.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import namedtuple, deque, defaultdict, Counter
import copy
import json
import os
import pickle
import random
import sys
import time
import uuid

# Third party
from absl import logging
from absl import flags
FLAGS = flags.FLAGS
from IPython import embed
from gevent import subprocess, queue, spawn
from tqdm import tqdm
import numpy as np


# Local
from color2class import update_state_names, color2classes
from compression import Compress as _Compress
COMPRESS = _Compress()
from helpers import Helpers as _Helpers
HELPERS = _Helpers()
from heuristics.heuristic_function import HeuristicFunction
from heuristics.grid import Grid
from inference.theory import Theory
from inference.experience_replay import experience_replay
from iw_table import IW_table as _IW_table
from node import Node, encode_node, decode_node
from planning.plan import Plan
from priority_queue import ReversePriorityQueue
from vgengine.systems.control import Controller as _Controller
from vgengine.systems import control

# Functions
# -----

# def adjust_state(state):
#     """Adjust state for scene state setting.

#     Temporary state adjustment. Everything that is being done in this function
#     should eventually be streamlined.
#         1. Forward_velocity -> velocity
#         2. Age = 0.

#     Args:
#         state(dict): description of game state.
#     -----
#     TODO(JP): delete this function.
#     """

#     # HACK(JP): complement root node.
#     state["dead_sprites"] = []
#     state["running"] = True
#     state["won"] = False
#     state["lost"] = False
#     state["ground_truth_conditions"] = defaultdict(set)
#     state["ground_truth_effects"] = defaultdict(set)


#####################
#                   #
#      Planner      #
#                   #
#####################

class Planner(object):
    """
    A class that manages the search for the best action sequence given an initial game
    state. A planner object uses a simulator (scene) of the environment given a model
    of the world (theory). A variation of best-first search is used to search over the vast
    action sequence solution space.

    Attributes:
        ACTION_LIMIT: limit the action rate of the agent. 1 action very N frames.
        AVAILABLE_ACTIONS: Availale action for particular game.
        theories:
        scene: game simulator.
        frontier: Priority queue to manage search method frontier order by best value.
        iw:
        cache: store simulation outcome of (state, action) pairs. Deterministic games.
        NUM_WORKERS: number of workers spawned.
        input_queue: queue with job information for workers.
        output_queue: queue with job output information for master.
        heuristic_weights: rule representation for heuristics.
        heuristic_params: function that is used to evaluate a node.

    Public functions:
        update_with_new_params:
        update_heuristic_params:
        update_curiosity:
        reset_planner: Reset planner parameters to initial values. In order to plan again.
        build_plan: Interface for planning.
        ibfs: Compute ITERATIVE BEST FIRST SEARCH lookahead.
        portfolio: Compute a PORTFOLIO parallel search strategy.
    """

    def __init__(
        self,
        theories,
        input_queue,
        output_queue,
        heuristic_weights={},
        heuristic_params={},
        object_classes={},
    ):
        self.ACTION_LIMIT = heuristic_params["ACTION_LIMIT"]
        self.AVAILABLE_ACTIONS = heuristic_params["AVAILABLE_ACTIONS"]
        self.ACTION_HOLD_STEPS = heuristic_params["ACTION_HOLD_STEPS"]
        self.theories = theories
        self.object_classes = object_classes
        self.imagined_theory = self.theories["best"].copy()
        self.imagined_sceme = self.imagined_theory.scene
        self.frontier = ReversePriorityQueue()
        self.iw = _IW_table()
        # self.cache = defaultdict(lambda: None)

        self.input_queue = input_queue
        self.output_queue = output_queue
        self.heuristic_weights = heuristic_weights
        self.heuristic_params = heuristic_params
        self.update_heuristic_params()

        self.zone_of_control = set()
        self.agent_objects = set()

    # Getters
    # ---

    def get_heuristic_params(self):
        return self.heuristic_params

    def get_poi_info(self):
        """Extract the poi relevant information in order to draw the positions in the image.
        """
        info = {}
        info["zone_of_control"] = self.HeuristicFunction.get_zone_of_control()
        info["ball_positions"] = self.HeuristicFunction.get_ball_positions()
        return info

    # Setters
    # ---

    def set_heuristic_params(self, heuristic_params):
        self.heuristic_params = heuristic_params

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    # Update
    # ---

    def update_with_new_params(self, heuristic_weights, heuristic_params):
        """Update heuristic parameters and weights."""
        self.heuristic_weights = heuristic_weights
        self.heuristic_params = heuristic_params
        self.update_heuristic_params()

    def update_heuristic_params(self):
        """Update heuristic objects by reinitializing."""
        self.heuristic_map = HELPERS.generate_heuristic_map(self.theories["best"])
        self.HeuristicFunction = HeuristicFunction(
            self.theories["best"],
            self.heuristic_weights,
            self.heuristic_params,
            self.ACTION_LIMIT,
            self.object_classes
        )

    def update_curiosity(self, **kwargs):
        """Update curiosity elements."""
        self.heuristic_params['curiosity_class_pairs'] = kwargs["curiosity_class_pairs"]
        self.heuristic_params['curiosity_termination_goals'] = kwargs["curiosity_termination_goals"]
        self.heuristic_params['curiosity_termination_class_pairs'] = kwargs["curiosity_termination_class_pairs"]
        self.heuristic_params['hyperaggressive_curiosity_termination_goals'] = kwargs["hyperaggressive_curiosity_termination_goals"]
        self.heuristic_params['hyperaggressive_curiosity_termination_class_pairs'] = kwargs["hyperaggressive_curiosity_termination_class_pairs"]
        self.heuristic_params['unknown_effects_to_avoid'] = kwargs["unknown_effects_to_avoid"]
        self.heuristic_params['unknown_effects_of_interest'] = kwargs["unknown_effects_of_interest"]

    def update_poi(self, state):
        """Update zone of control and make decision of whether to do small or big ZOC update.
        """
        agent_class = self.object_classes['agent_class'] if 'agent_class' in self.object_classes else None
        state_agent_objects = set()

        if agent_class != None:
            for _, obj in state["instances"].iteritems():
                if obj["name"] == agent_class:
                    state_agent_objects.add(obj["id"])

        if len(self.agent_objects.intersection(state_agent_objects)) > 0:
            self.heuristic_params["small_update_zone_of_control"] = True
            self.heuristic_params["big_update_zone_of_control"] = False
        else:
            self.heuristic_params["small_update_zone_of_control"] = False
            self.heuristic_params["big_update_zone_of_control"] = True
            self.zone_of_control = set()

        self.heuristic_params["zone_of_control"] = self.zone_of_control
        self.agent_objects = state_agent_objects

    def update_zone_of_control(self):
        """Zone of control in HeuristicFunction will include old and new observations.
        """
        self.zone_of_control = self.HeuristicFunction.get_zone_of_control()

    def reset_planner(self, theories, action_hold_steps, object_classes):
        """Reset planner parameters, theory and heuristic parameters."""
        self.iw.reset()
        self.theories = theories
        self.imagined_theory = self.theories["best"].copy()
        self.imagined_scene = self.imagined_theory.scene
        self.object_classes = object_classes
        self.update_heuristic_params()
        self.action_hold_steps = action_hold_steps

    # Search
    # ---

    def build_plan(self, name):
        """Interface for planning.

        Args:
            name: string that indicates which plan function to send back.
        Return:
            A function of the search algorithm selected.
        """
        logging.info("-"*15 +" START SEARCH {} ".format(name) + "-"*15)
        plans = {
            'breadth': self.breadth,
            'hybrid': self.hybrid,
            "ibfs": self.ibfs,
        }
        return plans[name]


    def breadth(self, theory, state, budget, depth, cache=True):
        """
        Arguments:
            theory: VGDL description of game. Model of how the world works.
            state: description of game state.
            budget: node expansion budget.
            cache: flag for indicating whether to use cache.

        Returns:
            list: list of dicts that contain descrption of plan steps.
            dict: information regarding plan found.
                explored_nodes: a dict with compressed explored nodes.
                catalogs: a dict that contains three catalogs for node decompression.
        -----
        TODO: make an object class.
        """
        self.imagined_theory = theory.copy()
        self.imagined_scene = self.imagined_theory.scene

        # update heuristic function
        self.HeuristicFunction.set_object_classes(self.object_classes)
        self.HeuristicFunction.update(
            self.theories["best"],
            state,
            self.heuristic_weights,
            self.heuristic_params,
        )

        root = Node(state)
        nodes = []
        all_explored_nodes = []
        q = queue.Queue()
        q.put((0, root))

        # Number of subgoals that we need to reach before we stop planning.
        num_required_subgoals = self.heuristic_params["num_required_subgoals"]

        is_done = False
        plan_info = {
            "num_nodes_explored": 0,
            "num_reached_subgoals": 0,
            "num_candidate_nodes": 0,
            "positions_of_interest": self.HeuristicFunction.positions_of_interest,
            "level_description": {},
        }
        values_per_level = defaultdict(lambda: [])

        for i in range(budget):

            # found subgoal win or global win state
            if is_done:
                break
            elif q.qsize() == 0:
                break

            _val, active_node = q.next()
            active_node.expanded = True
            self.HeuristicFunction.internal_update(active_node.state)

            actions = self.AVAILABLE_ACTIONS
            random.shuffle(actions)
            hold_action = random.sample([True, False], 1)
            hold_limit = 4 # TODO(JP): move to hyperparameters.
            shooting_keys = [control.Keyboard.K_SPACE]

            # expand search with available actions
            for a, action in enumerate(actions):

                for hold_action in [True, False]:
                    if action in shooting_keys and hold_action:
                        continue
                    plan_info["num_nodes_explored"] += 1
                    new_state = self.imagined_scene.simulate(
                        state=active_node.state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=False,
                        name=[FLAGS.game_name]
                    )


                    # HACK(JP): add last_pressed action
                    # We need to add this to the state because in discrete games
                    # last_pressed is always None. Because of none-actions between frames.
                    new_state["last_action"] = active_node.action
                    new_state["action"] = action
                    new_state["hold_action"] = hold_action
                    new_state["hold_limit"] = hold_limit


                    heuristic_thinks_is_win, val, val_dict, heuristic_loss = self.HeuristicFunction(new_state)
                    child = Node(
                        new_state,
                        action=action,
                        hold_action=hold_action,
                        val=val,
                        is_win= new_state["won"] or heuristic_thinks_is_win,
                        parent=active_node,
                        children={},
                        level=active_node.level + 1,
                        val_dict=val_dict,
                        loss=new_state["lost"] or heuristic_loss
                    )
                    active_node.children[a] = child
                    all_explored_nodes.append(child)
                    values_per_level[child.level].append(val)

                    if not child.loss:
                        q.put((val, child))
                        nodes.append(child)
                        plan_info["num_candidate_nodes"] += 1

                    if child.is_win and not child.loss:
                        plan_info["num_reached_subgoals"] += 1
                        if plan_info["num_reached_subgoals"] >= num_required_subgoals:
                            is_done = True

        self.update_zone_of_control()
        plan = self._find_best_plan(nodes, all_explored_nodes)

        # Condense values in each level to plan_info
        for level, values in values_per_level.iteritems():
            plan_info["level_description"][level] = {
                "max": max(values),
                "min": min(values),
                "mean": np.mean(values),
                "std": np.std(values),
                "number_of_nodes": len(values),
            }

        return plan, plan_info

    def ibfs(self, theory, state, budget, depth, cache=True):
        """Function that performs iterative best first search.

        Compute iterative best first search on action-sequence space with iterative with
        novelty check. This variation of best first search has a constraint on the depth
        of the search and is limited by a node expansion budget. A node expansion
        consist of computing all reachable states by performing each one of the
        available actions.State novelty is managed by an iterative width (IW) strategy
        that consists of verifying that a state passes a simple novelty test. The test
        verifies that a state is the first to make at least N atom conditions. For N = 1,
        if a state is the first to make (X=x) then it is considered novel and is not
        pruned from the search tree.

        Arguments:
            theory: VGDL description of game. Model of how the world works.
            state: description of game state.
            budget: node expansion budget.
            depth: depth limit for search.
            cache: flag for indicating whether to use cache.

        Returns:
            list: list of dicts that contain descrption of plan steps.
            dict: information regarding plan found.
                explored_nodes: a dict with compressed explored nodes.
                catalogs: a dict that contains three catalogs for node decompression.
        -----
        TODO: make an object class.
        """
        self.imagined_theory = theory.copy()
        self.imagined_scene = self.imagined_theory.scene

        # update heuristic function
        self.HeuristicFunction.set_object_classes(self.object_classes)
        self.HeuristicFunction.update(
            self.theories["best"],
            state,
            self.heuristic_weights,
            self.heuristic_params,
        )

        root = Node(state)
        nodes = []
        all_explored_nodes = []
        frontier = ReversePriorityQueue()
        frontier.put((0, root))

        # Number of subgoals that we need to reach before we stop planning.
        num_required_subgoals = self.heuristic_params["num_required_subgoals"]

        is_done = False
        plan_info = {
            "num_nodes_explored": 0,
            "num_reached_subgoals": 0,
            "num_candidate_nodes": 0,
            "positions_of_interest": self.HeuristicFunction.positions_of_interest,
            "level_description": {},
        }
        values_per_level = defaultdict(lambda: [])

        for i in range(budget):

            # found subgoal win or global win state
            if is_done:
                break
            # no more nodes to expand but enough budget to continue
            elif frontier.qsize() == 0:
                # increase iw stage and add all pruned states to frontier
                for elem in self.iw.pruned:
                    frontier.put(elem)
                self.iw.next_stage()
                # HACK: Handles case where there is an inconsistency between game and
                # extracted state. Possibly we want to increment the stage but sounds
                # like a highly unlikely scenario.
                if frontier.qsize() == 0:
                    break

            # update active node
            _val, active_node = frontier.get()
            # if active_node.level != 0:
            #     logging.info("Level: {} Last action: {} Action: {} Hold: {}".format(
            #             active_node.level,
            #             active_node.parent.action,
            #             active_node.action,
            #             active_node.hold_action
            #         )
            #     )
            active_node.expanded = True
            self.HeuristicFunction.internal_update(active_node.state)
            # print active_node

            # change available actions if conditions are met (breakout and aliens).
            # change_actions, _actions = HELPERS.filter_actions(active_node.state,
            #     self.HeuristicFunction.heuristic_params["objects_whose_trajectories_we_affect"],
            #     self.AVAILABLE_ACTIONS,
            #     self.heuristic_params["discrete_game"]
            #     )
            change_actions = False # HACK(JP): disable available actions update.

            actions = self.AVAILABLE_ACTIONS if not change_actions else _actions
            random.shuffle(actions)
            hold_action = random.sample([True, False], 1)
            hold_limit = 4
            shooting_keys = [control.Keyboard.K_SPACE]

            # expand search with available actions
            for a, action in enumerate(actions):
                for hold_action in [True, False]:
                    if action in shooting_keys and hold_action:
                        continue
                    plan_info["num_nodes_explored"] += 1
                    new_state = self.imagined_scene.simulate(
                        state=active_node.state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=False,
                        name=[FLAGS.game_name]
                    )

                    ## TEMPORARY FOR TESTING/DEVELOPMENT OF METACONTROLLER
                    # HELPERS.add_noise_to_state(new_state)

                    # HACK: add last_pressed action
                    # We need to add this to the state because in discrete games
                    # last_pressed is always None. Because of none-actions between frames.
                    new_state["last_action"] = active_node.action
                    new_state["action"] = action
                    new_state["hold_action"] = hold_action
                    new_state["hold_limit"] = hold_limit


                    heuristic_thinks_is_win, val, val_dict, heuristic_loss = self.HeuristicFunction(new_state)
                    child = Node(
                        new_state,
                        action=action,
                        hold_action=hold_action,
                        val=val,
                        is_win= new_state["won"] or heuristic_thinks_is_win,
                        parent=active_node,
                        children={},
                        level=active_node.level + 1,
                        val_dict=val_dict,
                        loss=new_state["lost"] or heuristic_loss
                    )
                    active_node.children[a] = child
                    all_explored_nodes.append(child)
                    values_per_level[child.level].append(val)

                    # NOTE(JP): IW is pruning too many states.
                    # if self.iw.is_novel(child):
                    self.iw.add(new_state)

                    if child.level < depth and not child.loss:
                        frontier.put((val, child))
                        nodes.append(child)
                        plan_info["num_candidate_nodes"] += 1

                    if child.is_win and not child.loss:
                        plan_info["num_reached_subgoals"] += 1
                        if plan_info["num_reached_subgoals"] >= num_required_subgoals:
                            is_done = True

        self.update_zone_of_control()
        plan = self._find_best_plan(nodes, all_explored_nodes)

        # Explored nodes
        # FIXME: Compress node - broke when more keys where added to state. For
        # controllers like Walkers. probably what happened is that now I am adding a new
        # key for controllers that I am not adding to the other objects, this might
        # cause problems in general. It might be better to create the key but keep
        # None value.
        # plan_info["explored_nodes"] = None
        # plan_info["catalogs"] = None
        # Compress and save nodeds that were explored during search. Send to master.
        # explored_nodes, catalogs = COMPRESS.compress_nodes(nodes)

        # LOG
        # logging.info("Number of pruned states {}".format(pruned_states))
        # logging.info("IW(1) Table: {}".format(len(self.iw.table)))
        # logging.info("Number of expanded nodes: {}".format(len(nodes)))
        # plan_info["num_nodes_explored"] = i # TODO: this is not the currect number

        # Condense values in each level to plan_info
        for level, values in values_per_level.iteritems():
            plan_info["level_description"][level] = {
                "max": max(values),
                "min": min(values),
                "mean": np.mean(values),
                "std": np.std(values),
                "number_of_nodes": len(values),
            }

        return plan, plan_info

    def hybrid(self, theory, state, budget, depth, cache=True):
        """
        A hybird search that begins with breadth first search until all the nodes
        in depth-level 3 have been expanded. Then, we do best-first search for a certain
        budget.

        Arguments:
            theory: VGDL description of game. Model of how the world works.
            state: description of game state.
            budget: node expansion budget.
            depth: depth limit for search.
            cache: flag for indicating whether to use cache.

        Returns:
            list: list of dicts that contain descrption of plan steps.
            dict: information regarding plan found.
                explored_nodes: a dict with compressed explored nodes.
                catalogs: a dict that contains three catalogs for node decompression.
        """
        self.imagined_theory = theory.copy()
        self.imagined_scene = self.imagined_theory.scene

        # update heuristic function
        self.HeuristicFunction.set_object_classes(self.object_classes)
        self.HeuristicFunction.update(
            self.theories["best"],
            state,
            self.heuristic_weights,
            self.heuristic_params,
        )

        root = Node(state)
        nodes = []
        all_explored_nodes = []


        # Number of subgoals that we need to reach before we stop planning.
        num_required_subgoals = self.heuristic_params["num_required_subgoals"]

        is_done = False
        plan_info = {
            "num_nodes_explored": 0,
            "num_reached_subgoals": 0,
            "num_candidate_nodes": 0,
            "positions_of_interest": self.HeuristicFunction.positions_of_interest,
            "level_description": {},
        }
        values_per_level = defaultdict(lambda: [])

        # PART 1: Breadth First Search
        # Expand up to depth-level 3
        q = queue.Queue()
        q.put((0, root))

        while True:
            # found subgoal win or global win state
            # if is_done:
            #     break

            if q.qsize() == 0:
                break

            _val, active_node = q.next()

            # if we reached max depth level then stop.
            MAX_LEVEL = 3
            if active_node.level >= MAX_LEVEL:
                break

            active_node.expanded = True
            self.HeuristicFunction.internal_update(active_node.state)

            actions = self.AVAILABLE_ACTIONS
            random.shuffle(actions)
            hold_action = random.sample([True, False], 1)
            hold_limit = 4 # TODO(JP): move to hyperparameters.
            shooting_keys = [control.Keyboard.K_SPACE]

            # expand search with available actions
            for a, action in enumerate(actions):
                for hold_action in [True, False]:
                    if action in shooting_keys and hold_action:
                        continue
                    plan_info["num_nodes_explored"] += 1
                    new_state = self.imagined_scene.simulate(
                        state=active_node.state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=False,
                        name=[FLAGS.game_name]
                    )

                    # HACK(JP): add last_pressed action
                    # We need to add this to the state because in discrete games
                    # last_pressed is always None. Because of none-actions between frames.
                    new_state["last_action"] = active_node.action
                    new_state["action"] = action
                    new_state["hold_action"] = hold_action
                    new_state["hold_limit"] = hold_limit

                    heuristic_thinks_is_win, val, val_dict, heuristic_loss = self.HeuristicFunction(new_state)
                    child = Node(
                        new_state,
                        action=action,
                        hold_action=hold_action,
                        val=val,
                        is_win= new_state["won"] or heuristic_thinks_is_win,
                        parent=active_node,
                        children={},
                        level=active_node.level + 1,
                        val_dict=val_dict,
                        loss=new_state["lost"] or heuristic_loss
                    )
                    active_node.children[a] = child
                    all_explored_nodes.append(child)
                    values_per_level[child.level].append(val)

                    if not child.loss:
                        q.put((val, child))
                        nodes.append(child)
                        plan_info["num_candidate_nodes"] += 1

        # PART 2: Best First Search
        # Transfer all the nodes from the queue to the frontier

        # Queue for best-first search
        frontier = ReversePriorityQueue()

        while not q.empty():
            frontier.put(q.next())

        # Keep expanding following the Best First Policy
        for i in range(budget):

            # found subgoal win or global win state
            if is_done:
                break
            # no more nodes to expand but enough budget to continue
            elif frontier.qsize() == 0:
                break
                # increase iw stage and add all pruned states to frontier
                # for elem in self.iw.pruned:
                #     frontier.put(elem)
                # self.iw.next_stage()

                # HACK: Handles case where there is an inconsistency between game and
                # extracted state. Possibly we want to increment the stage but sounds
                # like a highly unlikely scenario.
                # if frontier.qsize() == 0:
                #     break

            # update active node
            _val, active_node = frontier.get()

            active_node.expanded = True
            self.HeuristicFunction.internal_update(active_node.state)

            actions = self.AVAILABLE_ACTIONS
            random.shuffle(actions)
            hold_action = random.sample([True, False], 1)
            hold_limit = 4
            shooting_keys = [control.Keyboard.K_SPACE]

            # expand search with available actions
            for a, action in enumerate(actions):
                for hold_action in [True, False]:
                    if action in shooting_keys and hold_action:
                        continue
                    plan_info["num_nodes_explored"] += 1
                    new_state = self.imagined_scene.simulate(
                        state=active_node.state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=False,
                        name=[FLAGS.game_name]
                    )

                    ## TEMPORARY FOR TESTING/DEVELOPMENT OF METACONTROLLER
                    # HELPERS.add_noise_to_state(new_state)

                    # HACK: add last_pressed action
                    # We need to add this to the state because in discrete games
                    # last_pressed is always None. Because of none-actions between frames.
                    new_state["last_action"] = active_node.action
                    new_state["action"] = action
                    new_state["hold_action"] = hold_action
                    new_state["hold_limit"] = hold_limit


                    heuristic_thinks_is_win, val, val_dict, heuristic_loss = self.HeuristicFunction(new_state)
                    child = Node(
                        new_state,
                        action=action,
                        hold_action=hold_action,
                        val=val,
                        is_win= new_state["won"] or heuristic_thinks_is_win,
                        parent=active_node,
                        children={},
                        level=active_node.level + 1,
                        val_dict=val_dict,
                        loss=new_state["lost"] or heuristic_loss
                    )
                    active_node.children[a] = child
                    all_explored_nodes.append(child)
                    values_per_level[child.level].append(val)

                    # NOTE(JP): IW is pruning too many states.
                    # if self.iw.is_novel(child):
                    self.iw.add(new_state)

                    if child.level < depth and not child.loss:
                        frontier.put((val, child))
                        nodes.append(child)
                        plan_info["num_candidate_nodes"] += 1

                    if child.is_win and not child.loss:
                        plan_info["num_reached_subgoals"] += 1
                        if plan_info["num_reached_subgoals"] >= num_required_subgoals:
                            is_done = True

        self.update_zone_of_control()
        plan = self._find_best_plan(nodes, all_explored_nodes)

        # Condense values in each level to plan_info
        for level, values in values_per_level.iteritems():
            plan_info["level_description"][level] = {
                "max": max(values),
                "min": min(values),
                "mean": np.mean(values),
                "std": np.std(values),
                "number_of_nodes": len(values),
            }
        return plan, plan_info



    def no_plan(self, theory, state, action=None):
        """DEPRECATED
        TODO: Move to planner used to be in EMPA.
        """
        self.imagined_theory = theory.copy()
        self.imagined_scene = self.imagined_theory.scene
        adjust_state(state)
        hold_action = False

        new_state = self.imagined_scene.simulate(
            state=state,
            action=action,
            action_limit=self.ACTION_LIMIT,
            hold_action=hold_action,
            hold_limit=self.ACTION_HOLD_STEPS,
            record=False,
            name=[FLAGS.game_name]
        )
        plan = [
            {
                "state": new_state,
                "action": action,
                "value": 0,
                "parent_state": None,
                "value_dict": None,
                "hold_action": hold_action,
            }
        ]
        return plan

    #####################
    #                   #
    #      Private      #
    #                   #
    #####################

    def _find_best_plan(self, nodes, all_explored_nodes):
        """Find the best node and build plan.

        The steps to find the best plan are the following:
        1. Determine if there are any winning goals, append them to a winning node list.
            During the same iteration look for node with max value.
        2. If there are any winning nodes in the list then build plan according to
            shallwest and then max value.
        3. If max value node with the shortest path.

        Args:
            nodes: list of explored nodes (objects).
        Return:
            plan: list of action sequence, a complete copy of the best plan, references
                will be modified by compression.
        """
        # check if there are any winning nodes also keeptrack of the max value node and their
        winning_nodes = []
        max_value_nodes = []
        max_value = float("-inf")
        subgoal_reached = False
        self.nodes = nodes

        # There are no nodes of interest
        if len(nodes) == 0:
            # print "RANDOM PLAN"
            random_node = random.choice(all_explored_nodes) # NOTE(JP): should I choose the one with highest value?
            random_plan = self.new_reconstruct_plan(random_node, subgoal_reached)
            return random_plan

        has_leafs = True
        if all([node.expanded for node in nodes]):
            has_leafs = False

        for node in nodes:
            # We only want to consider leaf nodes

            if self.heuristic_params['only_leaf_selection']:
                if has_leafs and node.expanded:
                    continue

            if self.heuristic_params['aggregate_path_in_node_value']:
                node_value = node.get_node_aggregated_value()
                node_is_win = node.is_node_or_parents_a_win()
            else:
                node_value = node.val
                node_is_win = node.is_win

            if node_is_win:
                winning_nodes.append(node)
            elif node_value == max_value:
                max_value_nodes.append(node)
            elif node_value > max_value:
                max_value_nodes = [node]
                max_value = node_value

        # assert len(max_value_nodes) > 0, "Error: max_value_nodes is empty."

        # there are winning states
        if len(winning_nodes) > 0:
            if len(winning_nodes) == 1:
                best_node = winning_nodes[0]
                subgoal_reached = True
            else:
                # NOTE(JP): This is a strong preferences for the shortest path nodes.
                #           Ideally what we want is a weak preference for shortest path
                #           nodes. We need to think about how to do this.
                # -----
                # min_level = min(winning_nodes, key=lambda n: n.level).level
                # shortest_path_nodes = [node for node in winning_nodes if node.level == min_level]
                # best_node = max(shortest_path_nodes, key=lambda n: n.val)

                if self.heuristic_params['aggregate_path_in_node_value']:
                    best_node = max(winning_nodes, key=lambda n: n.get_node_aggregated_value())
                else:
                    best_node = max(winning_nodes, key=lambda n: n.val)
                subgoal_reached = True
        # no winning states select from max_value_nodes
        elif len(max_value_nodes) > 0:
            # select shallowest plan
            best_node = min(max_value_nodes, key=lambda n: n.level)
        else:
            logging.info("nodes: {}".format(nodes))
            logging.info("max_value_nodes: {}".format(max_value_nodes))
            logging.info("winning_nodes: {}".format(winning_nodes))
            raise Exception("")
            # return []

        logging.info("Best node value: {} - level: {}".format(best_node.val, best_node.level))
        logging.info("END")
        plan = self.new_reconstruct_plan(best_node, subgoal_reached)
        return plan

    def reconstruct_plan(self, node, subgoal_reached):
        plan_dict = []
        print node

        while node.parent is not None:  # while not reached root keep bulding plan
            d = {
                "state": node.state,
                "timestep": node.state["timestep"],
                "action": node.action,
                "parent_state": node.parent.state,
                "value": node.val,
                "value_dict": node.val_dict,
                "subgoal_reached_in_plan": subgoal_reached
            }
            plan_dict.append(d)
            node = node.parent

        plan_dict.reverse()  # reverse and correct action sequence

        # Create copy of plan. The referenced nodes will be changed durring compression
        # phase, thus we need to save complete action sequence.
        return copy.deepcopy(plan_dict)

    def new_reconstruct_plan(self, node, subgoal_reached):
        plan = Plan()
        while node.parent is not None:  # while not reached root keep bulding plan
            plan.add_step(node, subgoal_reached)
            node = node.parent

        # NOTE(JP): I think we are no longer doing the compression thing.
        # Create copy of plan. The referenced nodes will be changed durring compression
        # phase, thus we need to save complete action sequence.
        return copy.deepcopy(plan)

    def _sync_frontier(self, explored_nodes):
        """Synchronize frontires from different trajectories computed during portfolio.

        Args:
            explored_nodes:

        -------------------------------------
        NOTE: Don't reset frontier and identify elements that are in queue and don't
            insert them twice. Use a hash table using the id for each node as key.
        """
        # Reset frontier
        # self.frontier = ReversePriorityQueue()

        if type(explored_nodes) == type({}):
            for id, node in explored_nodes.iteritems():
                if node.val is not None:
                    self.frontier.put((node.val, node))
        else:
            for node in explored_nodes:
                if node.val is not None:
                    self.frontier.put((node.val, node))

    def _check_cache(self, state_action_hash):
        """Check if state has been computed before."""
        return True if self.cache[state_action_hash] != None else False

    def _update_cache(self, state_action_hash, end_state):
        """Save computed state in cache."""
        self.cache[state_action_hash] = end_state

    def _using_cache(self):
        """FOR LATER"""
        if self._check_cache(state_action_hash):
            # get new state from cache
            new_state = self.cache[state_action_hash]
        else:
            # simulate action and get reached state
            # new_state = self.imagined_scene.simulate(theory, active_node.state, action, self.ACTION_LIMIT)
            self._update_cache(state_action_hash, new_state)

    def _set_iw_table(self, iw1_table, iw2_table=None):
        """Set iw tables with information sent by master."""
        raise NotImplementedError
