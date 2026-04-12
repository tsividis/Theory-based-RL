"""
EMPA.py
-----
An Exploring Modeling and Planning Agent.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import namedtuple, deque, defaultdict
import copy
from copy import deepcopy
import cPickle as pickle
import json
import os
import random
import time
import uuid

# Third party
from absl import logging
from absl import flags
import gevent
from gevent import subprocess, queue, spawn
import ipdb
from IPython import embed
import numpy as np
from pprint import pprint
from tqdm import tqdm

# Local
from curiosity.curiosity import Curiosity
from grapher import Grapher
from hyperparameters import (
    EXPERIMENT_PARAMS,
    PERCEPTION_PARAMS,
    HEURISTIC_WEIGHTS,
    HEURISTIC_PARAMS,
    METACONTROLLER_PARAMS,
    PROPERTY_DETECTOR_PARAMS,
    MODEL_LEARNER_PARAMS,
    CONSISTENCY_PARAMS,
    OBJECT_PARSER_PARAMS,
    INTERPOLATION_PARAMS,
    STATE_ACTION_HISTORY_PARAMS,
    METAPERCEPTION_PARAMS
)
from inference.experience_replay import experience_replay
from inference.inference_engine import InferenceEngine
from inference.theory import Theory
from make_movie import generate_game_movie, make_movie_from_plan
from memory_monitor import MemoryMonitor
from metacontrol.metacontroller import Metacontroller
from object_concept_parser import ObjectConceptParser
from perception.perception_engine import PerceptionEngine
from perception.conncomp.metaperception import Metaperception
from perception.conncomp.state_action_history import alternate_trajectory_to_sah
from perception.conncomp.image_processing import draw_raw_game_frame
from planning.priority_queue import ReversePriorityQueue
from planning.planner import Planner
from planning.plan import Plan
from planning.node import Node, encode_node, decode_node
from tests.profiling.profile import measure_performance, log
from sah.state_action_history import StateActionHistory
from sah.trajectory import Trajectory
from utils import (
    toKey,
    dump_theory,
    assert_timestep_flags,
    print_experiment_configuration,
    write_config_file,
    load_custom_theories,
    rebuild_plan_frame_by_frame
)
from vgengine.systems import control
from vgengine.systems.control import Controller as _Controller


FLAGS = flags.FLAGS

# Parallelization
# -----
input_queue = queue.Queue()
output_queue = queue.Queue()


#####################
#                   #
#       EMPA        #
#                   #
#####################

class EMPA(object):
    """
    An Exploration, Modeling and Planning Agent (EMPA).

    Attributes:
        action (int): store last action taken by agent.
        plan (list): store computed plan.
        MAX_NUM_ACTIONS_TAKEN_FROM_PLAN (int): max number of actions to be performed from current plan.
        action_history (list): Actions performed.
        episode_record (list): list of lists that contains the states visited in each plan for each episode.
        ACTION_LIMIT (int): Max number of actions that an agent can take.
        theories (dict): dict with different theory objects for the game.
        AVAILABLE_ACTIONS (list): Action space.
        heuristic_params (dict): useful information for computing heuristic.
        heuristic_weights (dict): weights that desscribes importance of each heuristic state evaluation.
        make_movie (bool): whether to make movie of plan.
        curiosity (obj): object that manages the agent's observations and what it is curious about.
        metacontroller (obj): metacontroller object that regulates planner configurations.
        planner (obj): object that performs planning operations.
    """

    # Constructor
    # -----

    def __init__(self, hyperparameter_idxs, AVAILABLE_ACTIONS=[]):
        self.hyperparameter_idxs = hyperparameter_idxs
        self.AVAILABLE_ACTIONS = AVAILABLE_ACTIONS

        self.timestep = 0
        self.timestep_plan_states = 0

        self.num_episode = 0
        self.episode_record = []

        self.action = None
        self.action_cooldown = 0

        self.plan = Plan()
        self.hold_action = False
        self.action_to_hold = None
        self.action_holding = 0
        self.action_hold_cooldown = 1
        self.take_none_action = False
        self.random_action = None
        self.last_action = None

        self.sah_alternate = []  # NOTE (Alfredo): alternate SAH to test new sah construction
        self.observable_states = []
        self.action_history = []
        self.visited_states_in_episode = []  # NOTE(JP): this was used for consistency checking for planner.

        theory = Theory(base_desc_filename="examples/blank/blank.vgdl")
        self.theories = {'best': theory}
        self.object_classes = {}

        self.is_agent_frozen = False
        self.is_world_frozen = False
        self.unfreeze_ready = True
        self.unfrozen_ts = []

        self.imagined_non_empty_states = []
        self.imagined_plan_states_frame_by_frame = None
        self.imagined_observable_states = [None]

        # drawing
        self.planner_info = {}
        self.rules_info = set()

        # import module parameters from hyperparameter sets
        # TODO (Ajay): Pass hyperparameter_idxs as a class argument
        self.EXPERIMENT_PARAMS = EXPERIMENT_PARAMS[hyperparameter_idxs['experiment_params']]
        self.PERCEPTION_PARAMS = PERCEPTION_PARAMS[hyperparameter_idxs['perception_params']]
        self.heuristic_weights = HEURISTIC_WEIGHTS[hyperparameter_idxs['heuristic_weights']]
        self.heuristic_params = HEURISTIC_PARAMS[hyperparameter_idxs['heuristic_params']]
        self.METACONTROLLER_PARAMS = METACONTROLLER_PARAMS[hyperparameter_idxs['metacontroller_params']]
        self.PROPERTY_DETECTOR_PARAMS = PROPERTY_DETECTOR_PARAMS[hyperparameter_idxs['property_detector_params']]
        self.MODEL_LEARNER_PARAMS = MODEL_LEARNER_PARAMS[hyperparameter_idxs['model_learner_params']]
        self.CONSISTENCY_PARAMS = CONSISTENCY_PARAMS[hyperparameter_idxs['consistency_params']]
        self.OBJECT_PARSER_PARAMS = OBJECT_PARSER_PARAMS[hyperparameter_idxs['object_parser_params']]
        self.INTERPOLATION_PARAMS = INTERPOLATION_PARAMS[hyperparameter_idxs['interpolation_params']]
        self.STATE_ACTION_HISTORY_PARAMS = STATE_ACTION_HISTORY_PARAMS[hyperparameter_idxs['state_action_history_params']]
        self.METAPERCEPTION_PARAMS = METAPERCEPTION_PARAMS[hyperparameter_idxs['metaperception_params']]

        # derived hyps
        self.FRAMES_PER_ACTION = self.METACONTROLLER_PARAMS['FRAMES_PER_ACTION']
        self.DEFAULT_ACTION_HOLD_STEPS = self.METACONTROLLER_PARAMS['ACTION_HOLD_STEPS']
        self.ACTION_HOLD_STEPS = self.DEFAULT_ACTION_HOLD_STEPS
        self.ACTION_LIMIT = self.FRAMES_PER_ACTION
        self.INFERENCE_ENGINE_BOOSTRAP_STEPS = FLAGS.class_burn + FLAGS.action_burn
        self.MOVIE_CREATION_FREQUENCY = self.EXPERIMENT_PARAMS["movie_creation_frequency"]

        # Add-ons to hyp sets
        self.heuristic_params['AVAILABLE_ACTIONS'] = self.AVAILABLE_ACTIONS
        self.heuristic_params['ACTION_LIMIT'] = self.ACTION_LIMIT
        self.heuristic_params["ACTION_HOLD_STEPS"] = self.ACTION_HOLD_STEPS
        self.heuristic_params["solid_classes"] = []
        self.heuristic_params["object_classes"] = {}
        self.heuristic_params['planning_mode'] = "short-term"

        self.METACONTROLLER_PARAMS['INFERENCE_ENGINE_BOOSTRAP_STEPS'] = self.INFERENCE_ENGINE_BOOSTRAP_STEPS

        self.init_components()

        assert_timestep_flags()
        # print_experiment_configuration(self)
        # write_config_file(self)

        # DEBUG
        self.error_counter = 0

    # Public
    # -----

    def get_sah(self):
        return self.state_action_history.get_sah()

    def get_interpolated_sah(self):
        return self.state_action_history.get_interpolated_sah()

    def get_interpolated_and_extrapolated_sah(self):
        return self.state_action_history.get_interpolated_and_extrapolated_sah()

    def get_interpolated_and_extrapolated_state(self):
        return self.state_action_history.get_interpolated_and_extrapolated_state()

    def get_random_action(self):
        """Get the same random action for hold_limit steps, then sample new action."""
        return self.metacontroller.get_random_action()


    def get_next_action(self, obs, reward, done, info, ram=None):
        """Select an action given the state of the world.
        """
        self.ingest(obs, reward, done, info, ram)


        burn_in_steps = FLAGS.class_burn + FLAGS.action_burn

        # End of episode
        # ---
        if done:
            logging.info("Episode finished after {} timesteps".format(self.timestep))
            action = self.metacontroller.get_random_action()


            # self.update_metacontroller()
            # self.draw_game_frames(obs)
            generate_game_movie(self.timestep, self.MOVIE_CREATION_FREQUENCY)
            # self.update_memory_monitor()

            # NO
            # self.timestep_plan_states += 1

            # NO
            self.metacontroller.num_action_in_episode += 1
            self.timestep += 1
            self.action_history.append(action) # This action is not performed because the next episode will be a new one.

            return action

        # Burn-in period
        # ---
        elif self.timestep <= burn_in_steps:
            action = self.metacontroller.get_random_action()

        # Hold action
        # ---
        elif self.action_cooldown > 0:
            action = self.get_action_to_hold()
            self.action_cooldown -= 1
            self.action_holding -= 1

        # Select an action from plan
        # ---
        else:
            action = self.select_action()
            self.action_to_hold = action
            self.reset_action_cooldown()

        self.update_metacontroller()
        # self.draw_game_frames(obs)
        generate_game_movie(self.timestep, self.MOVIE_CREATION_FREQUENCY)
        # self.update_memory_monitor()

        # NO
        self.timestep_plan_states += 1
        # NO
        self.metacontroller.num_action_in_episode += 1
        self.timestep += 1
        self.action_history.append(action) # This action is not performed because the next episode will be a new one.

        return action

    # Private
    # -----

    def init_components(self):
        """Initialize pixel EMPA components.

        The components that are initialized:
            Consistency, Perception, Inference, Metacontroller, Curiosity and Planner.

        Non-core components:
            ObjectConceptParser, Grapher, MemoryMonitor and custom theories.
        """
        # initialize trajectory
        # ---
        self.metaperception = Metaperception(self.METAPERCEPTION_PARAMS)

        self.trajectory = Trajectory(
            self.INTERPOLATION_PARAMS
        )
        self.trajectory.set_metaperception(self.metaperception)

        # initialize perception
        # ---
        self.perception = PerceptionEngine(
            FLAGS.game_name,
            PERCEPTION_PARAMS=self.PERCEPTION_PARAMS,
            trajectory=self.trajectory,
        )

        # initialize state action history
        # ---

        self.state_action_history = StateActionHistory(
            trajectory=self.trajectory,
            STATE_ACTION_HISTORY_PARAMS=self.STATE_ACTION_HISTORY_PARAMS
        )

        # initialize metacontroller
        # ---
        self.metacontroller = Metacontroller(
            self,
            self.state_action_history,
            self.theories,
            self.object_classes,
            self.METACONTROLLER_PARAMS,
            self.CONSISTENCY_PARAMS
        )

        # initialize inference
        # ---
        self.inference = InferenceEngine(
            game=FLAGS.game_name,
            model_learner_parameters=self.MODEL_LEARNER_PARAMS,
            property_detector_parameters=self.PROPERTY_DETECTOR_PARAMS,
            bootstrap_steps=self.INFERENCE_ENGINE_BOOSTRAP_STEPS,
            metacontroller=self.metacontroller,
            frames_per_action=self.FRAMES_PER_ACTION,
            state_action_history=self.state_action_history
        )

        # initialize curiosity
        # ---
        self.curiosity = Curiosity(self.theories)

        # initialize planner
        # ---
        self.planner = Planner(
            self.theories,
            input_queue,
            output_queue,
            heuristic_weights=self.heuristic_weights,
            heuristic_params=self.heuristic_params,
            object_classes=self.object_classes
        )

        # initialize agent, ball, and bullet detector
        # ---
        self.object_concept_parser = ObjectConceptParser(self.OBJECT_PARSER_PARAMS)

        # initialize planner
        # ---
        self.grapher = Grapher()

        # initialize Memory Monitor
        # ---
        self.memory_monitor = MemoryMonitor()

        #  Load custom theory.
        # ---
        if FLAGS.load_theory:
            self.theories = load_custom_theories()
            self.inference.best_theory = self.theories["best"]
            self.metacontroller.update_theories(self.theories)


    def ingest(self, obs, reward, done, info, ram):
        """Ingest game frame with perception and inference engines.
        """
        self.grapher.update_grapher(reward, self.timestep)
        self.last_action = extract_last_action(self.action_history)
        self.perception.ingest(
            obs,
            ram,
            reward,
            done,
            info,
            self.last_action,
            self.timestep,
            self.num_episode,
            self.object_classes,
        )

        if self.trajectory.is_empty():
            return

        self.update_episode_information(done)
        self.state_action_history.update_sah_trajectories(self.perception.label_to_hue)

        # Frozen states
        self.is_agent_frozen = self.metacontroller.did_agent_freeze()  # HACK(JP): testing turning agent frozen off for breakout.
        self.is_world_frozen = self.metacontroller.did_world_freeze(
            self.state_action_history.get_state()
        )
        self.state_action_history.set_frozen_params(
            self.is_agent_frozen,
            self.is_world_frozen
        )

        self.inference.ingest(
            done=done,
            action_cooldown=self.action_cooldown,
            object_classes=self.object_classes
        )

        self.state_action_history.update_conditions_and_effects(
            self.inference.detected_conditions,
            self.inference.detected_effects
        )

        self.update_theories()
        self.update_object_concept_parser()
        # BUG(JP): Turned off temporarily. Until bug is fixed. Issue #188.
        # self.inference.rerun_controller_search()
        self.update_theories()
        self.update_curiosity()
        self.update_planner()

    def update_episode_information(self, done):
        """Update episode counter and trigger other module episode reset procedure."""
        if done:
            self.num_episode += 1
            self.reset_planning_resources_between_episodes()


    def update_theories(self):
        """Update theories in EMPA and Metacontroller."""
        # Exit we don't have a theory yet.
        if self.inference.best_theory == None:
            return

        theory = self.inference.best_theory
        theory._scene = None  # Requires re-initialization of scene?
        self.theories = {'best': theory}
        self.metacontroller.theories = self.theories
        # dump_theory(self.theories["best"], self.timestep, n=50)


    def update_curiosity(self):
        """Update curiosity component."""
        self.curiosity.update(
            self.theories,
            self.get_interpolated_and_extrapolated_state(),
            self.inference.full_detected_conditions,  # TODO(JP): write a get.
            self.object_classes
        )
        self.curiosity.update_unknown_effects_record(self.get_interpolated_and_extrapolated_sah())

    def update_planner(self):
        heuristic_params = self.planner.get_heuristic_params()
        heuristic_params["solid_classes"] = self.inference.get_solid_classes()
        heuristic_params["object_classes"] = self.object_classes
        heuristic_params["num_required_subgoals"] = self.metacontroller.get_num_required_subgoals()
        heuristic_params = self.planner.set_heuristic_params(heuristic_params)

        # update planner info for drawing
        self.planner_info["timestep"] = self.timestep

    def update_metacontroller(self):
        """
        This function orchestrates 3 processes:
            1. Update planner consistency every time we take an action.
            2. Update controller consistency on every timestep after initial burn.
            3. Update unfreeze_ready
        """

        # if we took an action from a plan then update planner consistency
        if (
            self.action_cooldown == self.FRAMES_PER_ACTION - 1
            and self.action_holding == self.ACTION_HOLD_STEPS - 1
        ):
            # Consistency
            self.observable_states.append(self.get_interpolated_and_extrapolated_state())
            self.metacontroller.update_planner_consistency(
                self.observable_states,
                self.imagined_observable_states,
                self.theories['best'].game_desc,
                self.is_agent_frozen,
                self.is_world_frozen,
            )

        # It doesn't make sense that we are trying that we have a index error here
        # we should neve be willing to access a state in the plan that doesn't exists.
        # Another thing that is weird is that this doesn't happen all the time.
        # - One idea is that when we fully execute the plan this happens.

        """

        I need to understand what is the timing of all this and get the time in sync.
        If we are updating the planner of the that from the plan that got us here then do t that way.
        OTherwise are we making a plan and storing the states in the plan for future use.

        We are currently running update metacontroller after we search for a new plan.
        To beging with if the episode is over then there should be no plan being made.
        We shouldn't search for a new plan because the episode is over instead just skip. to the next episode.
        Actually wwtf are we doing.

        Sounds like the problem is that the last step when we find done during frozen
        then we are reporting some information wrong.

        What we ought to do is that we should process all the information regardin ghte sate being observed but we shouldn't car for anyhing sports related out of our hads.
        """


        # Manage unfreeze ready
        # Unfreeze ready is the process of wainting for the next action after the game
        # froze.
        if self.imagined_plan_states_frame_by_frame != None:
            if self.is_agent_frozen or self.is_world_frozen:
                self.unfreeze_ready = False
            elif self.unfreeze_ready:
                # log relevant information
                try:
                    self.imagined_non_empty_states.append(
                        self.imagined_plan_states_frame_by_frame[self.timestep_plan_states]
                    )
                    unfrozen_sah_timestep = self.imagined_non_empty_states[-1]['timestep']
                    self.state_action_history.update_unfrozen_sah(unfrozen_sah_timestep)
                except:
                    self.error_counter += 1

                    logging.info("*"*50)
                    logging.info("BUG")
                    logging.info("Error counter: {}".format(self.error_counter))

                    logging.info("Unfreeze ready: {}".format(self.unfreeze_ready))
                    logging.info("is_agent_frozen {}".format(self.is_agent_frozen))
                    logging.info("is_world_frozen {}".format(self.is_world_frozen))
                    logging.info("length of plan {}".format(
                            len(self.imagined_plan_states_frame_by_frame)))
                    logging.info("timestep_plan_states {}".format(
                        self.timestep_plan_states))
                    logging.info("*"*50)

        # update controller consistency at every step after the initial burn
        # -----
        burn_steps = FLAGS.class_burn + FLAGS.action_burn
        if self.timestep > burn_steps:
            self.metacontroller.update_controller_consistency(
                self.state_action_history.get_unfrozen_sah(),  # NOTE (JP): Think if this should be interpolated
                self.imagined_non_empty_states,
                self.theories['best'].game_desc,
                self.is_agent_frozen,
                self.is_world_frozen,
                self.unfreeze_ready
            )

    def update_memory_monitor(self):
        """Sample process memory usage."""
        self.memory_monitor.record(self.timestep)
        self.memory_monitor.sample()
        self.memory_monitor.log()

        if self.timestep % 50 == 0:
            self.memory_monitor.dump()

    def update_object_concept_parser(self):
        """Run object concept parser to detect the agent, ball and bullets.
        ---
        TODO(JP): Refactor.
        """
        burn_steps = FLAGS.class_burn + FLAGS.action_burn
        if self.timestep >= burn_steps:
            if self.inference.property_detector.steps_since_last_compute == 0:
                self.object_concept_parser.detect_classes(
                    best_keyboard_controller_ever=self.inference.property_detector.best_keyboard_controller_ever,
                    interpolated_sah=self.get_interpolated_sah(),
                    object_classes=self.object_classes,
                    theories=self.theories,
                )

                self.object_classes = deepcopy(self.object_concept_parser.object_classes)
                self.inference.set_object_classes(self.object_classes)
                self.state_action_history.set_object_classes(self.object_classes)
                self.metacontroller.set_object_classes(self.object_classes)
                self.planner.set_object_classes(self.object_classes)

                # this should be managed by the object concept parser.
                if self.object_classes != {}:
                    logging.info('OBJECT CLASSES:')
                    for k, v in self.object_classes.items():
                        if k != 'agent_class':
                            logging.info("{}: class_name: {}, pos_or_vel: {}, walking_direction: {}".format(
                                    k, v[0], v[1], v[2]
                                )
                            )
                        else:
                            logging.info("{}: class_name: {}".format(k, v))


    def select_action(self):
        """Select action according to agent's current situation.
        -----
        TODO(JP): move function to metacontroller.
        TODO(JP): create a function in meta controller that can make decisions regarding:
            1. take action from previous plan.
            2. not worth planning.
            3. generate a new plan.
        """

        # World is frozen
        # ---
        if self.is_world_frozen:
            self.planner_info["plan"] = []
            action = self.metacontroller.get_random_not_none_action(self.last_action)
            self.hold_action = False
            self.reset_action_cooldown()
            logging.info('World is frozen - select random action ({})'.format(action))

        # Agent is frozen in game
        # ---
        elif self.is_agent_frozen:
            self.planner_info["plan"] = []
            action = self.metacontroller.get_random_movement_action(self.last_action)
            self.hold_action = True
            self.reset_action_cooldown()
            logging.info('Agent is frozen - select random action  ({})'.format(action))

        # Take action from old plan
        # ---
        elif self.metacontroller.take_action_from_old_plan(self.plan):
            self.planner_info["num_action_taken_from_plan"] = self.plan.get_last_step_executed()
            next_planner_step = self.plan.get_next_step()
            state = next_planner_step["state"]
            action = next_planner_step["action"]
            self.hold_action = next_planner_step["state"]["hold_action"]
            self.metacontroller.save_length_of_executed_plan(self.plan)
            self.imagined_observable_states.append(state)
            self.reset_action_cooldown()
            logging.debug("@"*50)
            logging.debug("TAKE ACTION FROM OLD PLAN: {}".format(action))
            logging.debug("@"*50)

        # Create a new plan
        # ---
        else:
            # Create new plan.
            action = self.create_new_plan()
            self.reset_action_cooldown()
            self.unfreeze_ready = True
            self.take_none_action = False

        self.metacontroller.num_action_in_episode += 1
        return action


    def create_new_plan(self):
        """Create a new plan using planner.

        Check metacontroller for success of re-planning parameters and make
        adjustments here, at which point all the relevant lists have the same
        length. You'll also need to track when you made the changes, so that you
        don't make changes 2x on the same info.

        TODO(JP): Refactor this function there is too much going on.
        """
        log("planning...")
        # self.plan.dump()
        self.planner_info = {}

        logging.info("="*75)
        logging.info(" "*32 + "CREATE PLAN")
        logging.info("="*75)
        # logging.info("Curiosity collision counts:")
        # logging.info(dict([(k,v) for k,v in self.curiosity.collision_counts.items() if v != 0]))
        # logging.info(self.curiosity.collision_counts)
        logging.info("Curiosity pairs of interest:")
        logging.info(self.curiosity.class_pairs_of_interest)
        logging.info("Curiosity hypothesized termination conditions:")
        logging.info(self.curiosity.hypothesized_terminations)
        logging.info("Curiosity hyperaggresive termination conditions:")
        logging.info(self.curiosity.hyperaggresive_hypothesized_terminations)
        logging.info("Unknown Effects of interest")
        logging.info(self.curiosity.unknown_effects_of_interest)
        logging.info("Unknown Effects to avoid")
        logging.info(self.curiosity.unknown_effects_to_avoid)

        self.metacontroller.save_length_of_executed_plan(self.plan)
        self.metacontroller.check_execution_ratio()
        # TODO(JP): select only the attributes that matter and log them.
        # logging.info("Metacontroller:")
        # self.metacontroller.print_metacontrol_params()

        logging.info('Action taken from NEW plan')
        self.planner.reset_planner(self.theories, self.ACTION_HOLD_STEPS, self.object_classes)
        self.planner.update_poi(self.get_interpolated_and_extrapolated_state())
        self.planner.update_curiosity(
            curiosity_class_pairs=self.curiosity.class_pairs_of_interest,
            curiosity_termination_goals=self.curiosity.hypothesized_terminations,
            curiosity_termination_class_pairs=self.curiosity.hypothesized_termination_associated_goal_gradient_classes,
            hyperaggressive_curiosity_termination_goals=self.curiosity.hyperaggresive_hypothesized_terminations,
            hyperaggressive_curiosity_termination_class_pairs=self.curiosity.hyperaggresive_hypothesized_termination_associated_goal_gradient_classes,
            unknown_effects_to_avoid=self.curiosity.unknown_effects_to_avoid,
            unknown_effects_of_interest=self.curiosity.unknown_effects_of_interest,
        )

        #for s,a in self.get_interpolated_and_extrapolated_sah()[-5:]:
        #    for k, obj in s['instances'].items():
        #        if obj['class_name'] == '600':
        #            logging.info('Bullet entering into planner {}'.format(str(obj)))

        plan, plan_info = self.planner.build_plan(self.heuristic_params["search"])(
            theory=self.theories['best'],
            state=deepcopy(self.get_interpolated_and_extrapolated_state()),
            budget=self.metacontroller.get_planning_budget(),
            depth=self.metacontroller.get_search_max_depth()
        )

        logging.info("-" * 50)
        logging.info("Plan Info:")
        logging.info(plan_info)
        logging.info("-" * 50)

        self.planner_info["positions_of_interest"] = plan_info["positions_of_interest"]

        # Special case
        # -----
        # NOTE(JP): This conditions handles the case where the planner didn't find a
        # a plan that doesn't end in loosing the game.
        if plan.empty():
            action = self.metacontroller.get_random_movement_action(self.last_action)
            self.hold_action = True
            self.reset_action_cooldown()
            logging.info('=' * 25 + 'Random PLAN ' + '='*25)
            logging.info('Action: {}'.format(action))
            logging.info('No plan found.')
            # TODO(JP): Probably we want to increase the budget of the planner and
            # kick-in some metacontroller mode thathandles this case.
            return action

        self.plan = plan
        self.reset_planning_resources_between_plans()

        # make plan movie
        imagined_theory = self.theories["best"].copy()
        imagined_scene = imagined_theory.scene

        if plan.get_length() > 0:
            # make_movie_from_plan(self.plan, imagined_scene)
            # TODO(JP): I should be generating the frames with a function that is not
            # part of the make_movie file. I should be creating the movie out of the
            # frames I'm sending in. That way I have the frames available in order to
            # check consistency at every step.

            #TODO: Only send the steps here
            self.imagined_plan_states_frame_by_frame = rebuild_plan_frame_by_frame(
                plan=self.plan.get_steps(),
                scene=imagined_scene,
                action_limit=self.ACTION_LIMIT,
                hold_limit=self.ACTION_HOLD_STEPS,
                timestep=self.timestep
            )
            self.timestep_plan_states = 0

        next_planner_step = self.plan.get_next_step()
        state = next_planner_step["state"]
        action = next_planner_step["action"]
        val = next_planner_step["value"]
        val_dict = next_planner_step["value_dict"]
        subgoal_reached_in_plan = next_planner_step["subgoal_reached_in_plan"]
        self.hold_action = next_planner_step["state"]["hold_action"]

        self.imagined_observable_states.append(state)
        logging.info("Explored nodes: {}".format(plan_info["num_nodes_explored"]))
        logging.info('Candidate nodes: {}'.format(plan_info["num_candidate_nodes"]))
        logging.info("Number of reached subgoals: {}".format(plan_info["num_reached_subgoals"]))
        logging.info('Plan size: {}'.format(self.plan.get_length()))

        self.metacontroller.plan_lengths.append(self.plan.get_length())
        self.metacontroller.plan_reached_subgoal.append(subgoal_reached_in_plan)
        self.metacontroller.explored_nodes.append(plan_info["num_nodes_explored"])

        logging.info('=' * 25 + ' PLAN ' + '='*25)
        self.planner_info["plan"] = []
        for index, step in enumerate(self.plan.get_steps()):
            logging.info("-"*10 + " ACTION: {} ".format(index+1) + "-"*10)
            logging.info(
                "action: {} hold_action: {} reward: {} subgoal_reached: {}".format(
                    toKey(step["action"]),
                    step["state"]["hold_action"],
                    step["value"],
                    step["subgoal_reached_in_plan"]
                )
            )
            logging.info(step["value_dict"])
            self.planner_info["subgoal_reached_in_plan"] = step["subgoal_reached_in_plan"]
            self.planner_info["plan"].append(
                {
                    "timestep": step["state"]["timestep"],
                    "action": toKey(step["action"]),
                    "hold_action": step["state"]["hold_action"],
                    "value": step["value"],
                    "value_dict": step["value_dict"],
                    "ground_truth_effects": step["state"]["ground_truth_effects"],
                    "ground_truth_conditions": step["state"]["ground_truth_conditions"],
                }
            )
        logging.info ("="*56)
        return action

    def get_action_to_hold(self):
        num_action_taken = self.FRAMES_PER_ACTION - 1 - self.action_cooldown
        if self.hold_action:
            return self.action_to_hold
        elif num_action_taken < self.ACTION_HOLD_STEPS and not self.hold_action:
            return self.action_to_hold
        else:
            return None

    def reset_action_cooldown(self):
        self.action_cooldown = self.FRAMES_PER_ACTION - 1
        self.action_holding = self.ACTION_HOLD_STEPS - 1

    def reset_planning_resources_between_plans(self):
        """Reset planning resources for agent."""
        self.MAX_NUM_ACTIONS_TAKEN_FROM_PLAN = self.plan.get_length() / self.ACTION_LIMIT
        self.planner_info["num_action_taken_from_plan"] = self.plan.get_last_step_executed()

    def reset_planning_resources_between_episodes(self):
        """Reset planning resources for agent."""
        if self.visited_states_in_episode:
            self.episode_record.append(self.visited_states_in_episode)
        if len(self.episode_record) > 1:
            print "found more than 1 episode in history"
            self.metacontroller.check_for_repeated_deaths(self.episode_record, 2)
        logging.info("Reset plan")
        self.plan = Plan()
        self.MAX_NUM_ACTIONS_TAKEN_FROM_PLAN = 1
        self.metacontroller.num_action_in_episode = 0
        self.action = None
        self.visited_states_in_episode = []


    def draw_game_frames(self, obs):
        """Draw variations of game frame.

        ----
        TODO(JP): [MEMORY] This could be a good function to send as a subprocess. I need
            parameters as kwargs.
        """
        controller_error_deltas = self.metacontroller.get_controllers_error_deltas_for_drawing(self.timestep)
        rules_info = self.inference.get_ranked_learned_rules()
        effects_in_timestep = self.inference.get_effects_in_timestep(self.timestep)
        conditions_in_timestep = self.inference.get_conditions_in_timestep(self.timestep)
        poi_info = self.planner.get_poi_info()
        grapher_info = self.grapher.get_drawing_info()

        img_config = {
            "world_frozen": self.is_world_frozen,
            "agent_frozen": self.is_agent_frozen,
            "no_plan": self.take_none_action,
            "controller_error_deltas": controller_error_deltas,
            "planner_info": self.planner_info,
            "poi_info": poi_info,
            "rules_info": rules_info,
            "effects_in_timestep": effects_in_timestep,
            "conditions_in_timestep": conditions_in_timestep,
            "object_classes": self.object_classes,
            "game_desc": self.theories['best'].game_desc,
            "grapher": grapher_info,
            "imagined_non_empty_states": self.imagined_non_empty_states,
            "timestep": self.timestep,
        }

        # Draw game image with logs
        # ----
        self.perception.draw_game_frames(img_config)

        # Draw game image without mods
        # ----
        # TODO(JP): Draw game frames with modifications to showcase work.

        # Useful images for debugging
        # ----
        #draw_raw_game_frame(obs, self.timestep)
        #self.perception.draw_interpolated_and_extrapolated_trajectory()
        # self.perception.draw_overlayed_frame()

    def dump_for_gui(self):
        """Dump information used by GUI."""
        self.perception.dump_images_for_gui()
        self.perception.build_objects_for_gui()
        self.perception.dump_pickles_for_gui(
            self.interpolated_and_extrapolated_sah, self.interpolated_sah
        )
        self.inference.dump_for_gui()



def extract_last_action(action_history):
    return action_history[-1] if len(action_history) > 0 else None

#####################
#                   #
#       Main        #
#                   #
#####################

def main():
    raise NotImplementedError

if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
