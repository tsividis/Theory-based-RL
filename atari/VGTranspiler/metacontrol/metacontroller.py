"""
metacontroller.py
----------

NOTE(JP): Create a inheritance pattern where we have different types of metacontrollers.
    InferenceMetacontroller, PlannerMetacontroller, PerceptionMetacontroller. They can
    share the consistency infrastructure.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict
import random
from math import ceil
import time
from copy import deepcopy


# Third party
from absl import logging
from absl import flags
from IPython import embed
import numpy as np
from pprint import pprint

# Local
from helpers import Helpers as _Helpers
from game_description_analysis import (
    player_emit_params,
    get_moving_classes,
    dangerous_classes,
    unpredictable_classes,
    player_classes,
)
from metacontrol.consistency import Consistency
from hyperparameters import CONSISTENCY_PARAMS
from tests.profiling.profile import measure_performance
from vgengine.systems import control


FLAGS = flags.FLAGS

HELPERS = _Helpers()



#####################
#                   #
#   Metacontroller  #
#                   #
#####################

class Metacontroller(object):
    """A metacontroller class that manages planning configurations for EMPA agent.

    Attributes:
        agent: EMPA agent object.
        theories: dict with different theory objects for the game.
        budget: node expansion budget for search.
        planning_mode: string that indicates planning mode.
        quitting:
        plan_lengths: list with size found plans.
        length_of_executed_plans: list with number of steps executed of each plan.
        explored_nodes: list with number of nodes explored per plan.
        steps_since_adjustment: number of steps seen since last parameter adjustment.
        plan_execution_ratio: ratio of steps executed from plans with respect to size.
        WINDOW_SIZE: window size for computing plan_execution_ratio.
        EVENT_THRESHOLDS: a dict with consistency event checks. Each key represents a
            different event that has its tolerated threshold as value.
        DISTANCE_THRESHOLD: a dict with consistency class type position checks. Each key
            represents a class type that has its tolerated threshold as value.
    """

    # TODO(JP): is it possible that we only receive METACONTROLLER_PARAMS
    def __init__(self, agent, state_action_history, theories, object_classes, METACONTROLLER_PARAMS, CONSISTENCY_PARAMS):
        self.agent = agent
        self.state_action_history = state_action_history
        self.AVAILABLE_ACTIONS = agent.AVAILABLE_ACTIONS
        self.theories = theories
        self.object_classes = object_classes
        self.planner_consistency = Consistency(METACONTROLLER_PARAMS, CONSISTENCY_PARAMS, type="planner", metacontroller=self)
        self.controller_consistency = Consistency(METACONTROLLER_PARAMS, CONSISTENCY_PARAMS, type="controller", metacontroller=self)
        self.budget = METACONTROLLER_PARAMS["budget"]
        self.search_max_depth = METACONTROLLER_PARAMS["search_max_depth"]
        self.sample_budget = False
        self.planning_mode = "short-term"
        self.consistent_plan = True # init plan as consistent
        # execution ratio deprecated
        self.WINDOW_SIZE = 2
        self.DESIRED_PLAN_EXECUTION_RATIO = 0.85
        self.num_required_subgoals = METACONTROLLER_PARAMS["num_required_subgoals"]

        # Used for tracking plan effectiveness
        self.plan_lengths = []
        self.length_of_executed_plans = []
        self.explored_nodes = []
        self.plan_reached_subgoal = []
        self.steps_since_adjustment = 0
        self.plan_execution_ratio = 1.0
        self.num_action_taken_from_plan = 0
        self.num_action_in_episode = 0

        self.game_froze = False
        # HACK(GENERAL: hard coding - Should variate deoending on screen size?)
        self.agent_freeze_step_threshold = 15
        self.world_freeze_step_threshold = 45
        self.number_of_frozen_observable_steps = 0
        self.frozen_actions = []
        self.spacebar_frozen_actions = []
        self.steps_since_objects_moved = 0
        self.timestep_to_world_freeze = {}
        self.num_timesteps_world_froze = 0
        self.consecutive_steps_with_movement = 0
        self.is_world_frozen = False
        self.num_unreached_subgoals = 0
        self.generic_burn_counter = 0

        # Consistency parameters
        # -----
        # TODO(JP): all the parameteres should be available in curiosity_params in EMPA.
        self.EVENT_THRESHOLDS = CONSISTENCY_PARAMS['EVENT_THRESHOLDS']
        self.DISTANCE_THRESHOLD = CONSISTENCY_PARAMS['DISTANCE_THRESHOLD']
        self.generate_class_categories_from_description(self.theories["best"].game_desc)

    def generate_class_categories_from_description(self, theory_game_desc):
        """Get entities from VGDL description using parser."""
        self.things_we_shoot = player_emit_params(theory_game_desc)
        self.moving_classes = get_moving_classes(theory_game_desc)
        self.dangerous_classes = dangerous_classes(theory_game_desc)
        self.unpredictable_classes = unpredictable_classes(theory_game_desc)
        self.unpredictable_dangerous_classes = list(
            set(self.unpredictable_classes).intersection(self.dangerous_classes)
        )
        self.moving_classes_we_dont_control = list(
            set(self.moving_classes) - set(self.things_we_shoot)
        )

    # METACONTROLLER (HYPERPARAMETERS)
    # ----

    def update(self):
        """Update metacontroller before performing an action."""
        consistency_monitor = self.consistency_check()
        self.consistent_plan = consistency_monitor["consistent"]

    def update_theories(self, theories):
        self.theories = theories

    def set_planning_mode(self, planning_mode):
        """Set planning mode in metacontroller."""
        self.planning_mode = planning_mode

    def set_planning_budget(self, budget):
        """Set planning budget in metacontroller."""
        self.budget = budget

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    def save_length_of_executed_plan(self, plan):
        self.length_of_executed_plans.append(plan.get_last_step_executed())

    #####################
    #                   #
    #      Planning     #
    #                   #
    #####################

    # Executive decisions on planing
    def get_search_max_depth(self):
        return self.search_max_depth

    def get_planning_budget(self):
        """Get current planning budget or random budget."""
        budgets = {"short-term": [200, 500, 1000], "long-term": [1000]}
        if self.sample_budget:
            return random.choice(budgets[self.planning_mode])
        return self.budget

    def get_classes_for_controller_search(self, classes):
        return self.controller_consistency.get_classes_for_controller_search(classes)

    def take_action_from_old_plan(self, plan):
        val = True
        if plan:
            val &= plan.more_actions_in_plan()
        val &= plan != None
        val &= not self.is_replanning_necessary()
        return val

    def take_none_action(self):
        player_class = self.object_classes['agent_class'] if 'agent_class' in self.object_classes else None
        ball_class = self.object_classes['ball_class'][0] if 'ball_class' in self.object_classes else None
        no_planning = not_worth_planning(
            deepcopy(self.state_action_history.get_interpolated_and_extrapolated_state()),
            player_class,
            ball_class,
            self.AVAILABLE_ACTIONS,
        )
        return no_planning

    def get_random_movement_action(self, last_action):
        """Select (no-replacement) one of each possible actions that make me move don't
        include None and spacebar (32) actions.
        """
        pop_action = True
        action_to_avoid = [None, 32]
        action_to_avoid.append(last_action)
        while pop_action:
            logging.debug("action pool: {}".format(self.frozen_actions))
            if len(self.frozen_actions) == 0:
                self.frozen_actions = deepcopy(self.AVAILABLE_ACTIONS)
                np.random.shuffle(self.frozen_actions)
                logging.debug("Resetting pool of actions")
            action = self.frozen_actions.pop()
            logging.debug("pop action: {}".format(action))
            pop_action = action in action_to_avoid
        return action

    def get_random_not_none_action(self, last_action):
        """Select (no-replacement) one of each possible actions don't include None actions.
        """
        pop_action = True
        action_to_avoid = [None]
        action_to_avoid.append(last_action)
        while pop_action:
            logging.debug("action pool: {}".format(self.spacebar_frozen_actions))
            if len(self.spacebar_frozen_actions) == 0:
                self.spacebar_frozen_actions = deepcopy(self.AVAILABLE_ACTIONS)
                np.random.shuffle(self.spacebar_frozen_actions)
                logging.debug("Resetting pool of actions")
            action = self.spacebar_frozen_actions.pop()
            logging.debug("pop action: {}".format(action))
            pop_action = action in action_to_avoid
        return action

    def get_random_action(self):
        """Get a sequence of length FRAMES_PER_ACTION with the same random action.
        """
        if self.generic_burn_counter  % 4 == 0:
            self.random_action = np.random.choice(self.AVAILABLE_ACTIONS)
        self.generic_burn_counter  += 1
        return self.random_action

    #  REPLAN

    def is_replanning_necessary(self):
        """Determine whether it's necessary to replan.

        Returns:
            bool: True, if we need to replan. False otherwise.
        """
        replan = False
        replan |= not self.planner_consistency.is_plan_consistent()

        if replan:
            logging.info("="*50)
            logging.info("Inconsistent plan: Replan ")
            logging.info("="*50)

        return replan

    def check_execution_ratio(self):
        """Verify plan execution ratio is above threshold. Otherwise adjust.
        -----
        TODO(JP): new name enforce_plan_execution_ratio.
        """
        self.steps_since_adjustment += 1
        self.update_plan_execution_ratio()
        if (
            self.plan_execution_ratio < self.DESIRED_PLAN_EXECUTION_RATIO
            and self.WINDOW_SIZE < self.steps_since_adjustment
        ):
            self.adjust_planning_params()
            self.steps_since_adjustment = 0

    def update_plan_execution_ratio(self):
        """Get plan execution ratio."""
        # Need at least one plan to update
        if len(self.plan_lengths) < 1:
            return

        window = min(len(self.plan_lengths), self.WINDOW_SIZE)
        executed_steps = sum(self.length_of_executed_plans[-window-1:-1])
        planned_steps = sum(self.plan_lengths[-window:])

        self.plan_execution_ratio = float(executed_steps) / float(planned_steps)

    def adjust_planning_params(self):
        """Adjust by planner and metacontroller parameters by a constant factor.

        Parameters being adjusted:
            - planning budget
            - modifier for calculating number of subgoals reached

        """
        mod = 1.0 # TODO: used to be 1.05
        self.budget = int(self.budget/mod)

    def consistency_check(self):
        """DEPRECATED
        Generate sanity check for current game state.

        Returns:
            dict: contains information regarding consistency state evaluation.
        """
        # init consistency monitor
        consistency_monitor = defaultdict(lambda: list())
        consistency_monitor["consistent"] = True

        # first step in game, nothing to do
        if self.agent.num_action_taken_from_plan == 0:
            return consistency_monitor

        # check consistency for each object in current game state
        game_current_state = self.agent.visited_states_in_episode[self.agent.num_action_in_episode - 1]

        for instance_id, instance in game_current_state["instances"].items():
            self.check_object_inconsistency(instance_id, consistency_monitor)

        # event type inconsistencies
        for consistency_type, threshold in self.EVENT_THRESHOLDS.items():
            number_of_inconsistencies = len(consistency_monitor[consistency_type])
            if threshold < number_of_inconsistencies:
                consistency_monitor["consistent"] = False
                logging.info(
                    "Inconsistency in {} surpassed threshold ({}): {}.".format(
                        consistency_type, threshold, number_of_inconsistencies
                    )
                )

        # position type inconsistencies
        for class_type, info in self._DISTANCE_THRESHOLD.items():
            mean_distance = np.mean(consistency_monitor[class_type])
            if info["threshold"] < mean_distance:
                consistency_monitor["consistent"] = False
                logging.info(
                    "Inconsistency in {} surpassed threshold ({}): {}.".format(
                        class_type, info["threshold"], mean_distance
                    )
                )

        # check consistency
        if not consistency_monitor["consistent"]:
            logging.info("\n\n" + " " * 19 + "INCONSISTENCY")
            for _id in consistency_monitor["inconsistent_ids"]:
                HELPERS.print_state_check(
                    _id,
                    game_current_state,
                    self.agent.plan[self.agent.num_action_taken_from_plan - 1]["state"],
                    self.agent.visited_states_in_episode[self.agent.num_action_in_episode]
                )
            # embed()

        return consistency_monitor


    # Event detection for planning
    def set_num_unreached_subgoals(self, num_unreached_subgoals):
        self.num_unreached_subgoals = num_unreached_subgoals


    def get_num_required_subgoals(self):
        return self.num_required_subgoals

    def did_agent_freeze(self):
        """Report if we are in a situation where the game froze.
        -----
        TODO: rewrite this function.
        """
        timestep = self.agent.timestep
        sah = self.state_action_history.get_sah()
        player = self.object_classes['agent_class'] if 'agent_class' in self.object_classes else None

        if len(sah) < 25:
            return False

        if player is None:
            return False

        action_yielded_movement = False
        initial_state = sah[timestep - 1][0]
        action = sah[timestep][1]
        end_state = sah[timestep][0]

        # TODO(JP): could I only check forward or back velocity.
        initial_position = get_instance_position(initial_state, player)
        end_position = get_instance_position(end_state, player)
        if initial_position != end_position or initial_position is None:
            action_yielded_movement = True

        logging.debug("="*50)
        logging.debug("AGENT FROZEN CHECK")
        logging.debug("timestep: {}".format(timestep))
        logging.debug("initial position: {}, end position: {}".format(initial_position, end_position))
        logging.debug("number_of_frozen_observable_steps: {}/{}".format(self.number_of_frozen_observable_steps, self.agent_freeze_step_threshold))

        if action_yielded_movement:
            self.number_of_frozen_observable_steps = 0
            self.game_froze = False
            logging.debug("ACTION YIELDED MOVEMENT, UNFREEZING")
            logging.debug("="*50)
            return False

        # Include the shooting action
        if action in (None, 32):
            logging.debug("{} ACTION PRESSED, NO UPDATE".format(action))
            logging.debug("="*50)
            return self.game_froze

        # I suspect that we are in a frozen state
        self.number_of_frozen_observable_steps += 1
        logging.debug("REMAINS FROZEN, INCREMENTING")
        logging.debug("="*50)
        if self.number_of_frozen_observable_steps < self.agent_freeze_step_threshold:
            return False

        self.game_froze = True
        # logging.debug("="*50)
        # logging.debug("AGENT FROZEN")
        # logging.debug("number_of_frozen_observable_steps: {}".format(self.number_of_frozen_observable_steps))
        # logging.debug("="*50)
        return True

    def did_world_freeze(self, state):
        timestep = self.agent.timestep
        sah = self.state_action_history.get_sah()
        player = [self.object_classes['agent_class']] if 'agent_class' in self.object_classes else []

        if len(sah) < 25:
            return False

        if len(player) == 0:
            return False

        classes_that_move = self.agent.inference.property_detector.classes_that_move
        self.timestep_to_world_freeze[timestep] = False

        for obj in state["instances"].values():
            if obj["name"] in classes_that_move and obj["name"] not in player:
                if obj["moved"]:
                    self.consecutive_steps_with_movement += 1
                    if self.consecutive_steps_with_movement > 5: # PARAM
                        if self.is_world_frozen:
                            logging.debug("WORLD unfroze things are moving again")
                        self.steps_since_objects_moved = 0
                        self.is_world_frozen = False
                    return False

        self.consecutive_steps_with_movement += 1
        self.steps_since_objects_moved += 1
        self.timestep_to_world_freeze[timestep] = True
        self.num_timesteps_world_froze += 1

        logging.debug("^" * 25)
        logging.debug("World froze")
        logging.debug("Moving classes: {}".format(classes_that_move))
        logging.debug("Players classes: {}".format(player))
        logging.debug("steps_since_objects_moved {}".format(self.steps_since_objects_moved))
        logging.debug("num_timesteps_world_froze classes: {}".format(self.num_timesteps_world_froze))
        logging.debug("^" * 25)

        if self.steps_since_objects_moved < self.world_freeze_step_threshold: # PARAM
            return False
        self.is_world_frozen = True
        logging.debug("WORLD FROZE Take random actions".format(self.steps_since_objects_moved))

        return True

    def check_object_inconsistency(self, instance_id, consistency_monitor):
        """DEPRECATED
        Check if a certain object (id) is inconsistent between game and plan.

        Args:
            instance_id (int): object id.
            consistency_monitor (dict): contains information regarding consistency state evaluation.
        """
        # consistency_monitor["ids"].append(instance_id) #TODO: comment out
        plan_expected_state = self.agent.plan[self.agent.num_action_taken_from_plan - 1]["state"]
        game_next_state = self.agent.visited_states_in_episode[self.agent.num_action_in_episode]

        # Check for new or missing objects
        existence_inconsistency, inconsistency_type = \
            HELPERS.check_instance_inconsistent_existence(
                plan_expected_state,
                game_next_state,
                instance_id
            )

        # add inconsistent id to appropiate category
        if inconsistency_type:
            consistency_monitor[inconsistency_type].append(instance_id)

        # Check for unexpected positions
        pos_inconsistency, distance = HELPERS.check_instance_inconsistent_position(
            plan_expected_state,
            game_next_state,
            instance_id
        )
        # add inconsistence distance to general position offset
        #TODO: do we want to add only the ones that are not zero?
        # if distance != 0.0:
        consistency_monitor["all"].append(distance)

        # evauate inconsistency according to object category
        name = HELPERS.get_object_name(instance_id, game_next_state)
        for object_type, info in self._DISTANCE_THRESHOLD.items():
            if name in info["classes"]:
                consistency_monitor[object_type].append(distance)
                if self._DISTANCE_THRESHOLD[object_type]["threshold"] < distance:
                    consistency_monitor["inconsistent_ids"].append(instance_id)

    def check_for_repeated_deaths(self, episode_record, cutoff):
        """Check for repeated deaths.

        Has agent died the same way (i.e., killed by the same object) multiple times?
        (Used for metacontroller policy)

        Args:
            episode_record (list): list of lists of visited states per episode.
            cutoff (int): number of repeated deaths tolerated.

        Returns:
            bool: True for repeated deaths surpassed cutoff point. False, otherwise.
        """
        count = 1
        for i in range(1, len(episode_record)):
            if (
                episode_record[i][-1]["lost"] == True
                and episode_record[i][-1]["ground_truth_conditions"]
                == episode_record[i][-1]["ground_truth_conditions"]
            ):
                count += 1
            else:
                break
        if count > cutoff:
            return True
        else:
            return False

    def check_for_moving_types(self, state):
        """Check for moving types.

        Another check for whether agent is in slow-moving games (where it's the only
        entity that generates motion).

        Args:
            state (dict): description of game state

        Returns:
            bool: True, if there are other moving types. False otherwise.
        """
        moving_types = False
        for moving_class in self.moving_classes_we_dont_control:
            if HELPERS.get_instances_in_state(state, moving_class):
                moving_types = True

        return moving_types

    def no_new_objects_in_a_while(self, state, age_cutoff):
        """Check if there are no new objects in a while.

        Avoids switching to long-range planning in games where, e.g., things spawn from
        time to time. For games like that it makes more sense to wait for spawns to happen,
        rather than assuming you're in a static environment.

        Args:
            state (dict): description of game state.
            age_cutoff (int): object's age cutoff point.

        Returns:
            bool: True, if we haven't seen new objects. False otherwise.
        """
        min_age = min(
            [
                obj["age"]
                for obj in state["instances"].values()
                if obj["name"] not in [self.things_we_shoot] + ["Player"]
            ]
        )

        if state["dead_sprites"]:
            time_since_last_kill = state["timestep"] - max(
                [
                    obj["age"]
                    for obj in state["dead_sprites"]
                    if obj["name"] not in self.things_we_shoot
                ]
            )
        else:
            time_since_last_kill = state["timestep"]

        if (min_age > age_cutoff) and (time_since_last_kill > age_cutoff):
            return True
        else:
            return False

    #####################
    #                   #
    #         CS        #
    #                   #
    #####################

    # Consistency for Property Detection

    def update_planner_consistency(self, observable_states, imagined_states, game_desc, is_agent_frozen, is_world_frozen):
        # Test unforzen consistency
        unfrozen_ts=[]

        if not is_agent_frozen and not is_world_frozen:
            unfrozen_observable_states = []
            for state in imagined_states:
                if state!= None:
                    state_ts = state['timestep']
                    for obs_state in observable_states:
                        if obs_state['timestep'] == state_ts:
                            unfrozen_observable_states.append(obs_state)
                            unfrozen_ts.append(state_ts)

            # Test unforzen consistency
            # logging.debug('PLANNER_CONSISTENCY_IMAGINED_TS')
            # logging.info(unfrozen_ts)

            self.planner_consistency.planner_update(unfrozen_observable_states, imagined_states, game_desc, is_agent_frozen)

    def update_controller_consistency(self, unfrozen_sah, imagined_states, game_desc, is_agent_frozen, is_world_frozen, unfreeze_ready):
        if not is_agent_frozen and not is_world_frozen:
            self.controller_consistency.controller_update(unfrozen_sah, imagined_states, game_desc, is_agent_frozen, unfreeze_ready)

    def decide_to_do_cs_for_class(self, class_name):
        """Decide whether to do controller search for class.

        Args
            class_name: ...
        Return:
            bool: True if we want to do controller search for that class. False otherwise.
        -----
        TODO(JP): I suspect this function is deprecated.
        """
        res = False
        average_error_for_class = []
        if class_name in self.controller_consistency.delta_classes_to_timesteps.keys():
            for ts, delta in self.controller_consistency.delta_classes_to_timesteps[class_name].iteritems():
                average_error_for_class.append(delta)
            class_error = np.mean(average_error_for_class)
            if self.controller_consistency.consistency_threshold < class_error:
                res = True
        return res

    # Draw game frames
    # -----

    def get_controllers_error_deltas_for_drawing(self, timestep):
        """Get the controller error deltas for the current timestep and the one before.
        ----
        TODO(JP): this function should be refactored for clarity.
        """
        controller_error_deltas = ({},)
        delta_timesteps_to_classes = self.controller_consistency.delta_timesteps_to_classes
        if timestep in delta_timesteps_to_classes.keys():
            if timestep - 1 not in delta_timesteps_to_classes.keys():
                controller_error_deltas = (delta_timesteps_to_classes[timestep],)
            else:
                controller_error_deltas = (
                    delta_timesteps_to_classes[timestep],
                    delta_timesteps_to_classes[timestep - 1]
                )
        return controller_error_deltas



    # Logging
    # -----
    # TODO(JP): Only log relevant details.

    def print_metacontrol_params(self):
        """Print metacontroller information"""
        fields_to_print =[
            'consecutive_steps_with_movement',
            'consistent_plan',
            'explored_nodes',
            'frozen_actions',
            'game_froze',
            'is_world_frozen',
            'length_of_executed_plans',
            'num_action_in_episode',
            'num_action_taken_from_plan',
            'num_required_subgoals',
            'num_timesteps_world_froze',
            'num_unreached_subgoals',
            'number_of_frozen_observable_steps',
            'plan_execution_ratio',
            'plan_lengths',
            'plan_reached_subgoal',
            'planning_mode',
            'steps_since_adjustment',
            'steps_since_objects_moved'
        ]
        logging.info({k:v for k, v in self.__dict__.iteritems() if k in fields_to_print})

#####################
#                   #
#     Functions     #
#                   #
#####################

def get_instances_in_state(state, name):
    return {k: v for k, v in state['instances'].items() if v['name'] == name}

def get_instance_position(state, name):
    """Get position of first found instance of class name."""
    for id, instance in state['instances'].iteritems():
        if instance['name']==name:
            return instance['position']
    return None


def not_worth_planning(state, player_class, ball_class, AVAILABLE_ACTIONS):
    """DEPRECATED
    Return True for doing plan. False otherwise.

    Check for 2 conditions:
        (1) Continuous game.
        (2) object of interest is moving along the perpendicular axis to the
            player's control axis and towards the player.
    """
    # NOTE: PT1 check axis
    # FIXME(JP): this is not true for PONG.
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

    players = get_instances_in_state(state, player_class).values()
    instances = get_instances_in_state(state, ball_class).values()

    if len(players) == 0 or len(instances) == 0:
        return False
    else:
        player = players[0]
        instance = instances[0]


    if x_axis["active"]:
        # player is on top of the ball
        if player["position"][1] - instance["position"][1] > 0:
            # positive means agent is on top of ball
            if instance['back_velocity'][1] < 0:
                return True
        # player to the below of the ball
        elif player["position"][1] - instance["position"][1] != 0:
            # negative it means agent is below of ball
            if instance['back_velocity'][1] > 0:
                return True

    if y_axis["active"]:
        # player to the right of the ball
        if player["position"][0] - instance["position"][0] > 0:
            # positive means its to the left
            if instance['back_velocity'][0] < 0:
                return True
        # player is to the left of the ball
        elif player["position"][0] - instance["position"][0] != 0:
            # negative it means it is to the right
            if instance['back_velocity'][0] > 0:
                return True

    return False
