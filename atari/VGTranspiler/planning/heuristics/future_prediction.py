"""
future_prediction.py
----------
"Gretzky mode": skate to where the puck is going to be, not where it already is :)


How to use:

    New attribute in FuturePrediction class:
        self.positions_of_interest = set()

    0. get_zone_of_control(state, N)

    1. First check if certain conditions are being met for updating positions of interest.
        >>> update_positions_of_interest(state, self.objects_whose_trajectories_we_affect, 10)

    2. Evaluating a node state in terms of position of interest.
        >>> value = get_value_position_of_interest(state)
        0

TODO: class docstring.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import namedtuple, deque, defaultdict
import copy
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
from heuristic_constants import INTERACTION_TYPES
from inference.theory import Theory
from ..iw_table import IW_table as _IW_table
from ..node import Node, encode_node, decode_node
from make_movie import make_movie_from_frames
from game_description_analysis import (
    instance_count_params,
    interaction_params,
    subgoal_gradient,
)
from vgengine.systems import control

#####################
#                   #
# future_prediction #
#                   #
#####################


class FuturePrediction(object):
    """
    A class that computes

    Attributes:
        name: name of heuristic in this case "rollout".
        heuristic_params: useful information for computing heuristic.
        HeuristicFunction: HeuristicFunction object used to evaluate states in rollout.

        num_rollouts: number of random rollouts to perform in single state evaluation.
        depth: depth of the rollouts. Number of steps of random actions in rollout.
        discount_factor: discounting factor for present valuation of rewards.
        projectiles_shot_by_player: classes of objects "shot" by player.
        objects_whose_trajectories_we_affect: classes of objects that I can interaction with.

        Environment
        ACTION_LIMIT: control actions per frame. Defined in agent level.
        theory: current description of game computed in inference.
        scene: state simulator.
        color2classes: object for interpreting color of objects as class names.


        iw1_table: set that stores single atomic truths observed.
        iw2_table: set that stores pairs of atomic truths observed.
        objects: objects that have been seen in during the game.

        positions_of_interest:
        zone_of_control:
        make_movie:

    Public functions:
        __call__:
        check_poi_conditions:
        get_future_states_counterfactual:
        get_future_states:
        get_object_future_states:
        get_zone_of_control:
        update_positions_of_interest:
        check_position_of_interest:
        get_value_position_of_interest:
        is_there_a_reachable_position_of_interest:
        is_position_of_interest:

    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.num_rollouts = heuristic_params["num_rollouts"]
        self.depth = heuristic_params["rollout_depth"]
        self.discount_factor = heuristic_params["rollout_discount_factor"]
        self.projectiles_shot_by_player = heuristic_params["projectiles_shot_by_player"]
        self.objects_whose_trajectories_we_affect = heuristic_params[
            "objects_whose_trajectories_we_affect"
        ]
        self.object_classes = heuristic_params["object_classes"]
        self.HeuristicFunction = heuristic_params["HeuristicFunction"]
        self.heuristic_params = heuristic_params
        self.ACTION_LIMIT = self.HeuristicFunction.ACTION_LIMIT
        self.ACTION_HOLD_STEPS = heuristic_params["ACTION_HOLD_STEPS"]
        self.theory = self.HeuristicFunction.theory
        self.scene = self.HeuristicFunction.scene
        self.AVAILABLE_ACTIONS = heuristic_params["AVAILABLE_ACTIONS"]
        # self.color2classes = heuristic_params["color2classes"]
        self.make_movie = False  # XXX: Do we ever want to record rollouts?
        self.positions_of_interest = set()
        self.active = check_poi_conditions(self.heuristic_params)
        self.poi_hit = 1
        self.poi_loose = -1
        self.poi_steps = 10
        self.ball_positions = []

    def __call__(self, state):
        subgoals_reached = []
        ball_class = (
            self.object_classes["ball_class"][0]
            if "ball_class" in self.object_classes
            else None
        )

        # FIXME(JP): We are calling update_positions_of_interest manny more times
        # than we should. We should call it once, after updating the ZOC and
        # computing the ball trajectory. The POI found should be used for finding
        # the best plan. This function should be calles as many times
        # as create_new_plan.
        if self.active:
            if len(self.positions_of_interest) == 0:
                self.update_positions_of_interest(state, self.poi_steps, ball_class)
            win, value, subgoals_reached = self.get_value_position_of_interest(state)
            return win, value, subgoals_reached
        else:
            return False, 0, subgoals_reached

    def get_future_states_counterfactual(self, state, N, objects_to_omit):
        """Predict N steps forward for all instances.

        Args:
            state: initial state.
            N: number of steps to simulate.
            objects_to_omit: list of objects (IDs) won't be considered in simulation. So
                the simulation is: "what if these objects never existed?"

        Return
            List of the predicted states.
            Return future states for the next N timesteps, omitting the presence of all
            objects in objects_to_omit. Does not include current state.
        ----------
        """

        # copy the state for safety
        state = copy.deepcopy(state)

        # Remove objects that are not relevant
        for obj in objects_to_omit:
            state["instances"].pop(obj, None)

        return get_future_states(self, state, N)

    def get_future_states(self, state, N):
        """Predict N steps forward for all instances.

        Args:
            state: initial state.
            N: number of steps to simulate.

        Return
            List of the predicted states.
            Return future states for the next N timesteps, omitting the presence of all
            objects in objects_to_omit. Does not include current state.
        ----------
        """

        # copy the state for safety
        state = copy.deepcopy(state)

        # store future states
        future = []

        # simulate and save
        for i in xrange(N):
            state = self.scene.simulate(
                state=state,
                action=None,
                action_limit=self.ACTION_LIMIT,
                hold_action=False,
                hold_limit=self.ACTION_HOLD_STEPS,
                record=self.make_movie,
                name=[FLAGS.game_name],
            )
            future.append(state)

        # # Save in planner
        # self.future = future

        return future

    def get_object_future_states(self, state, N, object_of_interest):
        """Predict N steps forward for a list of specific instances.

        Args:
            state: initial state.
            N: number of steps to simulate.
            object_of_interest: instance class.

        Return:
            object_future: trajectory of particular instances in the future.
        ----------
        """
        # copy the state for safety
        state = copy.deepcopy(state)
        object_futures = []
        object_classes = self.heuristic_params["object_classes"]
        player_class = (
            object_classes["agent_class"] if "agent_class" in object_classes else None
        )
        ball_class = (
            object_classes["ball_class"][0] if "ball_class" in object_classes else None
        )
        bottom_barrier = "-4" if FLAGS.game_name == "Pong" else "-2"

        # simulate and save
        for i in xrange(N):
            states = self.scene.frame_simulate(
                state=state,
                action=None,
                action_limit=self.ACTION_LIMIT,
                hold_action=False,
                hold_limit=self.ACTION_HOLD_STEPS,
                record=self.make_movie,
                name=[FLAGS.game_name],
            )

            for state in states:
                future_object = {}
                # for obj in object_of_interest:
                # logging.info("Ball class: {}".format(ball_class))
                id, info = HELPERS.get_object_of_interest(state, ball_class)
                future_object[id] = (
                    state["instances"][id] if id in state["instances"] else {}
                )

                object_futures.append(future_object)

            # stop simulation when game is over
            if state["lost"] or state["won"]:
                break
            elif does_interaction_of_interest_happen_to_classes_in_state(
                state, "Contact", player_class, ball_class
            ):
                break
            elif does_interaction_of_interest_happen_to_classes_in_state(
                state, "Contact", bottom_barrier, ball_class
            ):
                break

        return object_futures

    def get_zone_of_control(self, state, budget):
        """Get/Update zone of control using breadth first search.

        Explore control zone from current space XXX add new states to rollout attribute.
        Do optimistic BFS (using IW) to get all possible future locations the object
        (which we control) can inhabit. Should update a global dictionary that is also
        update with empirically-observed positions for that object.

        Args:
            state: initial state.
            budget: Breadth first node budget.
        ----------
        TODO: change function name.. to update.
        """
        # HACK(JP): If the zone of control is big enough then stop adding data points.
        # This is not the cleanest way to do itbut will work for now.
        zone_of_control = self.heuristic_params["zone_of_control"]

        ZOC_budget = 1500
        if len(zone_of_control) > ZOC_budget:
            return zone_of_control

        root = Node(state)
        queue = deque([root])
        iw = _IW_table()
        if self.heuristic_params["small_update_zone_of_control"]:
            budget = 10
        logging.info("initial ZOC size: {}".format(len(zone_of_control)))
        logging.info("Budget: {}".format(budget))

        for i in tqdm(range(budget)):
            if len(queue) == 0:
                for elem in iw.pruned:
                    queue.append(elem[1])
                iw.next_stage()

            active_node = queue.popleft()
            active_node.expanded = True

            for a, action in enumerate(self.AVAILABLE_ACTIONS):
                for hold_action in [True, False]:
                    new_state = self.scene.simulate(
                        state=active_node.state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=False,
                        name=[FLAGS.game_name],
                    )

                child = Node(
                    new_state,
                    action=action,
                    val=0,
                    parent=active_node,
                    children={},
                    level=active_node.level + 1,
                )

                if iw.is_novel(child):
                    player = self.heuristic_params["player_classes"]
                    player_position = HELPERS.get_instance_position(
                        new_state, player
                    )

                    h, w = state["props"]["height"], state["props"]["width"]
                    out_of_bounds = np.any(np.array(player_position) < 0)
                    out_of_bounds |= player_position[0] > w
                    out_of_bounds |= player_position[1] > h

                    if player_position and not out_of_bounds:
                        zone_of_control.add(player_position)

                    active_node.children[a] = child
                    queue.append(child)
                    iw.add(new_state)

        player = self.heuristic_params["player_classes"]
        player_position = HELPERS.get_instance_position(state, player)
        if player_position:
            logging.debug(
                "PLAYER POS (class: {}) in zone of control: {}".format(
                    player, player_position
                )
            )

        logging.debug("Zone of Control")
        logging.debug("Size: {}".format(len(zone_of_control)))

        return zone_of_control

    def get_ball_positions(self, state, budget, object_of_interest):
        """We should get the trajectory of the ball only once during the search for a
        plan. We are not planning deep enough so that we actually want to see what
        happens when the ball hit's the paddle of some object we are actually
        modifying during the plan.
        """
        # NOTE: If we want to detect events change this function to future_states
        objects_future = self.get_object_future_states(
            state, budget, object_of_interest
        )

        # Reset ball positions
        self.ball_positions = []
        for future_state in objects_future:
            for instance_id, instance in future_state.iteritems():
                # FIXME(JP): what's up with this FIXME?
                if instance_id == None:
                    continue
                self.ball_positions.append(instance["position"])

        return self.ball_positions

    #####################
    #    Positions of   #
    #     interest      #
    #####################

    # NOTE: BLOCK 1 - update set
    def update_positions_of_interest(self, state, num_steps, objects_of_interest):
        """Update global set of positions of interest.

        Get all positions of interest for player given object of interest and
        number of steps to walk into the future. Objects of interest will be found
        here: heuristic_params["objects_whose_trajectories_we_affect"].

        Args:
            state: description of game state.
            objects_of_interest: objects of interest for current game.
            num_steps: number of steps to simulate.
        """
        # Base case: No update if there is position of interest.
        # TODO: Replace with is_there_a_reachable_position_of_interest
        if len(self.positions_of_interest) > 0:
            return

        max_distance = 10
        player_positions = [
            player_position
            for player_position in self.heuristic_params[
                "HeuristicFunction"
            ].zone_of_control
        ]

        player_position_of_interest = set()
        if player_positions and self.ball_positions:

            arr_1 = np.array(self.ball_positions)[:, None, :]
            arr_2 = np.array(player_positions)[None, :, :]

            distance_matrix = np.linalg.norm(arr_1 - arr_2, axis=-1) + 1
            ind = np.unravel_index(np.argmin(distance_matrix), distance_matrix.shape)

            min_distance = distance_matrix[ind]
            player_position_of_interest = {player_positions[ind[1]]}
            if min_distance > max_distance:
                player_position_of_interest = set()

        # update position of interest
        self.positions_of_interest.update(player_position_of_interest)
        if self.positions_of_interest:
            logging.debug("Positions of interest:")
            logging.debug(self.positions_of_interest)
        self.HeuristicFunction.set_positions_of_interest(self.positions_of_interest)

    def check_position_of_interest(self, future_state):
        """Store players position that are at most X units away from object.

        Determine positions of interest for a player given a future state a dict of
        objects of interest.

        Args:
            future_state: dictionary with probably many instances of interest.

        Return:
            player_position_of_interest, set with player's positions of interest for
                current planning session.
        """
        min_distance = float("inf")  # TODO: Remove this is here for logging purposes
        player_position_of_interest = set()
        for player_position in self.heuristic_params[
            "HeuristicFunction"
        ].zone_of_control:
            for instance_id, instance in future_state.iteritems():
                distance_to_obj = HELPERS.distance_between_positions(
                    instance["position"], player_position
                )
                if distance_to_obj < min_distance:
                    min_distance = distance_to_obj
                    player_position_of_interest = {player_position}
        return player_position_of_interest

    def get_value_position_of_interest(self, state):
        """Given a state return the value associated to positions of interest.

        Args:
            state: description of game state.

        Returns:
            val: value associated to closesness to positions of interest.
        """
        subgoal_reached = []
        # get detected player and ball classes
        object_classes = self.heuristic_params["object_classes"]
        player_class = (
            object_classes["agent_class"] if "agent_class" in object_classes else None
        )
        ball_class = (
            object_classes["ball_class"][0] if "ball_class" in object_classes else None
        )

        # Return value associated to distance of closest poi.
        gg = GoalGradient("goal_gradient", self.heuristic_params)
        value = gg.custom_goal_gradient(
            state, self.positions_of_interest, instance_of_interest=player_class
        )

        # Hit ball
        if does_interaction_of_interest_happen_to_classes_in_state(
            state, "Contact", ball_class, player_class
        ):
            subgoal_reached.append(
                (
                    "FuturePrediction/PaddleBallCollision",
                    {"agent": player_class, "ball": ball_class},
                )
            )
            logging.debug(
                "subgoal reached: ball({}) hit paddle ({})".format(
                    ball_class, player_class
                )
            )
            heuristic_win = True
            return heuristic_win, self.poi_hit + value, subgoal_reached

        return False, value, subgoal_reached

    def is_there_a_reachable_position_of_interest(self, state):
        """DEPRECATED.
        Determine if there is a position of interest in the future that is reachable in
        time (eventually space).

        Thinking about space:
        - For grid games we can use manhattan distance.
        - For continuous game we could use a simulation where we give a constraint on the
        number of steps and do a simulation, feels that it's quite complicated. Avergage
        speed and some proxy function to determine if it were possible to get there.

        Args:
            state: description of game state.

        Returns:
            True, if there is a reachable poi from current state. False otherwise.
        ----------
        FIXME: We are not using timestep
        """
        current_timestep = state["timestep"]
        x, y = HELPERS.get_instance_position(state, "Player")

        for poi in self.positions_of_interest:
            if current_timestep < poi.timestep:
                return True
        return False

    def is_position_of_interest(self, state):
        """Determine whether to do a rollout/predict future.

        Args:
            state: description of game state.

        Returns:
            True, if state is position of interest. False otherwise.
        """
        player_id, player_info = HELPERS.get_object_of_interest(state, "Player")
        player_position = player_info["position"]
        if player_position in self.positions_of_interest:
            return True
        return False

    def _dead_end(self, theory, state, threshold, budget=100, depth=100):
        """
        DEPRECATED
        TODO: Perform a search to verify that current end state is not a dead end.
        This was working in planner.py but it makes more sense for it to be a heuristic.
        Will eventually adapt and integrate.
        ---
        IN planner:
        # deadend = []
        # for i in xrange(10):
        #     deadend.append(self._dead_end(theory, child.state,  threshold = 5, budget=50))
        # end = float(sum(deadend))/ len(deadend) <= .2
        # if end:

        """

        root = Node(state)  # init exploration tree
        nodes = [root]  # create list of states, purpose finding best plan.
        frontier = ReversePriorityQueue()  # add root node to queue
        frontier.put((0, root))
        is_done = False
        iw = _IW_table()

        for i in tqdm(range(budget)):

            if is_done:
                break
            elif frontier.qsize() == 0:
                break

            # update active node
            _val, active_node = frontier.get()
            active_node.expanded = True

            # change available actions if conditions are met (only breakout and aliens).
            change_actions, _actions = HELPERS.filter_actions(
                active_node.state,
                self.HeuristicFunction.heuristic_params[
                    "objects_whose_trajectories_we_affect"
                ],
                self.AVAILABLE_ACTIONS,
                False,
            )
            actions = self.AVAILABLE_ACTIONS if not change_actions else _actions

            hold_action = random.sample([True, False], 1)
            # expand search with available actions
            for a, action in enumerate(actions):
                # TODO(JP): Test.
                for hold_action in [True, False]:
                    new_state = self.scene.simulate(
                        state=state,
                        action=action,
                        action_limit=self.ACTION_LIMIT,
                        hold_action=hold_action,
                        hold_limit=self.ACTION_HOLD_STEPS,
                        record=self.make_movie,
                        name=[FLAGS.game_name],
                    )

                    # HACK: add last pressed action
                    # We need to add this to the state because in discrete games last
                    # pressed is always None. Because of None actions in between frames.
                    new_state["last_action"] = active_node.action

                    (
                        heuristic_thinks_is_win,
                        val,
                        val_dict,
                        heuristic_loss,
                    ) = self.HeuristicFunction(new_state)

                    child = Node(
                        new_state,
                        action=action,
                        val=val,
                        is_win=new_state["won"] or heuristic_thinks_is_win,
                        parent=active_node,
                        children={},
                        level=active_node.level + 1,
                        val_dict=val_dict,
                        loss=new_state["lost"] or heuristic_loss,
                    )
                    active_node.children[a] = child  # add child node to tree

                    if iw.is_novel(child):
                        iw.add(new_state)
                        nodes.append(child)

                        if child.level < depth and not child.loss:
                            frontier.put((val, child))
                        if child.level >= threshold and not child.loss:
                            is_done = True

        dead_end = not is_done
        # try:
        #     not_loosing_nodes = [node for node in nodes if node.state["lost"] == False]
        #     max_level = max(not_loosing_nodes, key=lambda n: n.level).level
        #     # print "Max level: ", max_level
        #     # print "dead end: ", dead_end
        # except:
        #     pass
        #     # print "No nodes..."
        return dead_end


# Helpers
# -----


def check_poi_conditions(heuristic_params):
    """Verify if POI should be used for computing value in current game

    Verify that properties of the game satisfy our current hypothesis for poisition
    of interest being useful in a game. We discussed that breakout and pong would
    satisfy this conditions:
        (1) I can interact with the object.
        (2) I can modify the objects trajectory without me or it dying.
        (3) It contributes to instance count subgoal in some direct or indirect way.
        (4) Check that the is involved in a PhysicsCollision with the agent.

    Returns:
        True, if POI should be used. False otherwise.
    """
    # (1) Get object that you can interact with
    class_of_interest = set(heuristic_params["objects_whose_trajectories_we_affect"])
    logging.info("check_poi_conditions: classes we can interact with", class_of_interest)

    # (2) Remove the objects than an interaction results in the death of player.
    for classes in heuristic_params["loss_associated_goal_gradient_classes"]:
        if "Player" in classes:
            classes_to_discard = set([c for c in classes if c != "Player"])
            class_of_interest.discard(classes_to_discard)
    logging.info(
        "check_poi_conditions: removed classes that cause player death",
        class_of_interest,
    )

    # (3) if there is a class in that satisfies previous conditions that
    # is also associated with a winning subgoal.
    # NOTE:This may not apply to breakout; be careful.
    classes_winning = set()
    for classes in heuristic_params["win_associated_goal_gradient_classes"]:
        classes_winning.update(set([c for c in classes if c != "Player"]))
    class_of_interest.intersection_update(classes_winning)
    logging.info(
        "check_poi_conditions: update with win associated goal gradient classes",
        class_of_interest,
    )

    # (4) class is solid
    # solid_classes = set(heuristic_params["solid_classes"])
    # class_of_interest = class_of_interest.intersection(solid_classes)
    # logging.info("check_poi_conditions: class is solid", class_of_interest)

    # --------------------------------------------------
    # HACK(JP): POI activation
    # Only activate when
    # --------------------------------------------------
    return FLAGS.game_name in ["Breakout", "Pong"]
    # --------------------------------------------------

    if len(class_of_interest) > 0:
        return True


def does_interaction_of_interest_happen_to_classes_in_state(
    state, interaction_type, class1, class2=None
):
    multiple_timestep_events = (
        state["ground_truth_conditions"].values()
        + state["ground_truth_effects"].values()
    )
    for timestep_events in multiple_timestep_events:
        for event in timestep_events:
            if does_interaction_of_interest_happen_to_classes_in_rule(
                event, interaction_type, class1, class2
            ):
                return True

    return False


def does_interaction_of_interest_happen_to_classes_in_rule(
    rule_clause, interaction_type, class1, class2=None
):
    rule_predicate = rule_clause[0]
    res = rule_predicate in INTERACTION_TYPES[interaction_type]
    res &= class_pair_in_rule_clause(rule_clause, class1, class2)
    return res


def class_pair_in_rule_clause(rule_clause, class1, class2=None):
    rule_class_pair = rule_clause[1]

    if class2 is None:
        if class1 in rule_class_pair:
            return True
    else:
        if (class1, class2) == rule_class_pair or (class2, class1) == rule_class_pair:
            return True
    return False
