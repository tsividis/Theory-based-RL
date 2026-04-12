"""
controller_search.py
-----
Search for the controller-parameters combination that has the least error when
reproducing states of state_action_history.


    Vocabulary:
        1. keymap: the mapping of an action into the forces applied to the object along the X-axis and Y-axis.
            > keymap = Mapping(key : ACTION(action_type, params=[acceleration_x, acceleration_y])
        2. ActionSet: set of keymaps that describe the faculty of a controller.
            > ActionSet = [
                Mapping(key : ACTION(action_type, params=[acceleration_x, acceleration_y]),
                Mapping(key : ACTION(action_type, params=[acceleration_x, acceleration_y])
            ]
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter, defaultdict, OrderedDict
import copy
from copy import deepcopy
import hashlib
import random
import uuid
import pickle

# Third party
from absl import app
from absl import flags
from absl import logging
from IPython import embed
import numpy as np
import tqdm
from tqdm import tqdm

# Local
from constants import (
    KEY_CODES,
    PRESS_TYPE_CODES,
    CODE_TRANSLATE,
    CONTROLLER_LIBRARY,
    BULLET_CONTROLLER_LIBRARY,
    ACTION_SET_LIBRARY
)
from controller_search_structures import (
    Action,
    ActionSet,
    Controller,
    Mapping,
    VelocityParam,
    ForceParam,
    PressType,
    ListPARAM,
    DiscreetRange,
    Constant,
)
from experience_replay import experience_replay
from theory import Theory
from vgtranspiler.engine.vgdl_object import VGDLObject
from vgtranspiler.lexicon.vgdl.vgdl_property import BodyType
from vgengine.systems import control
from physics_optimizer import get_leaf_class_names
from load_theory import load_theory, load_theory_blank

FLAGS = flags.FLAGS

if __name__ == "__main__":
    flags.DEFINE_string("replay", None, "Path to replay file.", short_name="r")
    flags.DEFINE_string("base_theory", None, "Path vgdl description.")
    flags.DEFINE_string("class_name", None, "Which class to optimize.")


#####################
#                   #
#     Functions     #
#                   #
#####################

def enforce_canonical_movement(acceleration):
    """Set movement of non-dominant axis to zero.
    """
    idx = np.argmax([abs(acceleration[0]), abs(acceleration[1])])
    no_idx = 0 if idx == 1 else 1
    acceleration[no_idx] = 0.
    return acceleration

def key_code_filter(key_codes, acceleration):
    """Filter according to key_code inductive bias.

    Args:
        key_code (int): key
        accelerations (tuple): tuple with accelerations (X, Y).

    Returns:
        bool: key code is consistent with canonical movement.
    ----
    NOTE(JP): Currently added a "weak?" (not that weak) inductive bias. A stronger
    version would include that the magnitude of the acceleration is dominant along
    the axis of the expected movement.
    NOTE(JP): What bias should SPACE have? Nothing for now. Maybe something to do with
        object emissions? Movement along an axis we are not moving? Movement along both axis?
    HACK(JP): expecting movements to be greater than 1. Avoid getting keymaps that
    result in no movement.
    """
    idx = np.argmax([abs(acceleration[0]), abs(acceleration[1])])

    if (
        control.Keyboard.K_RIGHT in key_codes
        and acceleration[0] > 0
        and idx == 0
    ):
        return True
    elif (
        control.Keyboard.K_LEFT in key_codes
        and acceleration[0] < 0
        and idx == 0
    ):
        return True
    elif (
        control.Keyboard.K_UP in key_codes
        and acceleration[1] > 0
        and idx == 1
    ):
        return True
    elif (
        control.Keyboard.K_DOWN in key_codes
        and acceleration[1] < 0
        and idx == 1
    ):
        return True
    elif control.Keyboard.K_SPACE in key_codes:
        return True
    return False

def reset_theory(theory, state_action_history):
    """If we modified a theory with some new controllers, we want to reinitialize
    the scene.
    """
    theory._scene = None
    state, _ = state_action_history[0]
    theory.scene.set_state(state, planner_state=False, create_mode=True)
    # NOTE(JP): WEIRD why does this solve the inconsistency. Why do we need to take a
    # first step so that everything works.
    theory.scene.step(action=None)
    theory.scene.step(action=None)


#####################
#                   #
# ControllerSearch  #
#                   #
#####################

# TODO(JP): use experience_replay_window_size
WINDOW_SIZE = 15

class ControllerSearch(object):
    """Manage controller search for a given set of class ids.

    """

    def __init__(self,
        base_theory,
        state_action_history,
        class_descriptions={},
        enforce_single_keyboard=False,
        object_classes={},
        verbose=True,
        effective_evidence_observations=100
    ):
        self.base_theory = base_theory
        self.state_action_history = state_action_history
        self.class_descriptions = class_descriptions
        self.enforce_single_keyboard = enforce_single_keyboard
        self.object_classes = object_classes
        self.verbose = verbose,
        self.effective_evidence_observations = effective_evidence_observations

        # use mean cooldown steps to parametrize a controller type that required cooldown.
        self.mean_cooldown = True

    # Public
    # ------

    def run_controller_search(self,
        class_name,
        detected_conditions=[],
        class_percentage_moved=0,
        custom_controller_lib=None,
        cache=None,
        verbose=True
    ):
        """Find best controller-actionset pair for class.

        Args:
            class_name ([type]): [description]
            base_theory ([type]): [description]
            state_action_history ([type]): [description]
            class_descriptions (dict, optional): [description]. Defaults to {}.
        """
        # TODO(JP): could go.
        logging.debug("*"*75)
        logging.debug(" "* 20 +  "run_controller_search - class: {}".format(class_name))
        logging.debug("*"*75)

        # init useful storage variables
        self.controller_evaluation = []

        controller_errors = self.evaluate_candidate_controllers(
            class_name=class_name,
            detected_conditions=detected_conditions,
            class_percentage_moved=class_percentage_moved,
            custom_controller_lib=custom_controller_lib,
            cache=cache,
            verbose=verbose,
        )

        if controller_errors != None and len(controller_errors) != 0:
            best_controller_description, second_best_controller_description = self.find_best_controllers(controller_errors)

            if verbose:
                logging.debug("="*50)
                logging.debug("BEST controller: {}, BEST params: {}, BEST error: {}".format(
                        best_controller_description["name"],
                        best_controller_description["params"],
                        best_controller_description["error"],
                    )
                )
                logging.debug("BEST Action Set: {}".format(best_controller_description["mappings"]))

            self.set_best_controller(
                class_name,
                self.base_theory,
                best_controller_description
            )

            class_to_candidate_controllers = {class_name: controller_errors}

            return best_controller_description, second_best_controller_description, class_to_candidate_controllers

        if verbose:
            logging.debug("="*50)
            logging.debug("NO CONTROLLER WERE EVALUATED. SO STICK WITH OLD CONTROLLER")
        return None, None, None


    # Private
    # ------

    def find_best_controllers(self, controller_errors):
        """Select controller with least error and second best non-keyboard controller.
        """
        # handle empty list.
        if controller_errors == None or len(controller_errors) == 0:
            return None

        sorted_controllers = sorted(controller_errors, key = lambda x: x['error'])

        # best controller
        best_controller_description = sorted_controllers[0]

        # find next best non-keyboard controller
        if 'Keyboard' in str(best_controller_description['name']):
            second_best_controller_description = next(x for x in sorted_controllers[1:] if 'Keyboard' not in str(x['name']))
        else:
            second_best_controller_description = None

        return best_controller_description, second_best_controller_description

    def find_best_controller_params(
        self,
        class_name,
        controller,
        action_set,
        window_size,
        detected_conditions=[],
        best_controller_params = [],
        continuous_motion=True,
        cache=None,
        verbose=False
    ):
        """Search for the best parameters for a given controller; return error.

        The search consists of modifying controller with the hypothesized parameters. Then,
        the replay error of each state in the SAH is computed and the accumulated error
        is assigned to the parameters set. The parameters set with the lowest error
        is returned.

        Example:
            The Walker controller has the following parameter space:
                > [["LEFT"], ["RIGHT"], ["UP"], ["DOWN"]]

        Args:
            class_name (string): class name in theory.
            base_theory (Object): a VGDL Theory object.
            state_action_history (list): list of (action, state) tuples.
            controller (Object): a VGDL Controller object.

        Returns:
            float: error associated to best parameters.
            list: best found parameters for controller.
        """
        def param_space(params):
            if len(params) == 0:
                yield []
            elif len(params) == 1:
                for value in params[0]:
                    yield [value]
            else:
                for value in params[0]:
                    for rest in param_space(params[1:]):
                        yield [value] + rest

        best_params = None
        best_error = float("inf")
        best_timestep_to_error = {}

        for params in param_space(controller.params):

            # TODO: when we recieve best_controller_params only compute best parameters.
            self.mutate_controller(class_name, controller.name, params)
            reset_theory(self.base_theory, self.state_action_history)

            # only print when checink best params and verbose flas is ON
            mod_verbose = verbose  # best_controller_params == params and

            # Build controller_id
            controller_id ="{}.{}.{}.{}".format(
                controller.name,
                params,
                str(hashlib.sha1(str(class_name)).hexdigest()),
                hash(tuple(action_set.mappings))
            )

            # Run experience replay
            timestep_to_error = experience_replay(
                    self.state_action_history,
                    self.base_theory,
                    window_size=window_size,
                    detected_conditions=detected_conditions,
                    instance_name=class_name, # TODO: consistency in names.
                    continuous_motion=continuous_motion,
                    class_name=class_name,
                    controller_id=controller_id,
                    cache=cache,
                    verbose=mod_verbose
                )

            # Cache errors for controller parametrization
            cache.save_errors(class_name, controller_id, timestep_to_error)

            # Retrieve error from the last effective 100 steps
            # FIXME: it's not weighted according to the number of objects in the step.
            error = cache.get_error_from_window(class_name, controller_id, window_size=self.effective_evidence_observations)

            # NOTE(JP): previous implementation
            #   NOTE(JP): This line makes the error non-interpretable.
            #   The error we are reporting is linked to the window size when it shouldn't.
            # error = np.sum(error) / (steps_not_missing * window_size)

            # logging.debug("CONTROLLER: {}, params: {}, error: {}".format(controller.name, params, error))
            if error < best_error:
                best_error = error
                best_params = params
                best_timestep_to_error = timestep_to_error


        return best_error, best_params, best_timestep_to_error

    def find_keymap_candidates(self, class_name, key_codes, action_set_name):
        """Find candidate keymaps based on class accelerations.

        Return
            list: candidate accelerations tuples.
        """
        def get_class_accelerations(sah, class_name):
            """Get all accelerations that objects from class presented in sah.
            """
            return [
                obj.get("back_acceleration", (0.,0.))
                for state, _ in sah
                for _, obj in state["instances"].iteritems()
                if str(obj["name"]) == class_name
            ]

        CONST = 100.
        candidates = set()
        # TODO(JP): this should come from class profiler.
        accelerations = get_class_accelerations(self.state_action_history, class_name)
        if action_set_name[-1] != 'V':
            theory_object = [c for c in self.base_theory.game_desc['descriptions']['classes'] if c['name'] == class_name][0]
            mass = theory_object['props']['mass']
            mod_accelerations = [np.array([dx,dy]) * CONST * mass for dx,dy in accelerations]
        else:
            mod_accelerations = [np.array([dx,dy]) * CONST for dx,dy in accelerations]

        # filter: canonical movement
        for acceleration in mod_accelerations:
            if key_code_filter(key_codes, acceleration):
                candidate = tuple(enforce_canonical_movement(acceleration))
                if candidate not in candidates:
                    candidates.add(candidate)

        return list(candidates)

    def find_best_keymap(
        self,
        controller,
        action_set,
        impulse,
        class_name,
        action_set_name,
        cache,
        verbose=False
    ):
        """Find best impulse (acceleration) tuple for key code.

        Given a specific controller and action set. Find the best keymap.

        We iterate over a 1 step window because we ....

        Returns:
            tuple: accelerations for key_code.
        """
        best_modified_mapping = None

        key_names = [m.inputs[0] for m in action_set.mappings]

        # Add impulse parameters to mapping. Add non-continuous motion when required.
        modified_mapping = self.mutate_mapping(key_names, impulse, action_set.continuous_motion, action_set_name)

        # evaluate error for single step window.
        error, _, _ = self.evaluate_error(
            controller,
            modified_mapping,
            class_name,
            # window_size=1,
            continuous_motion=action_set.continuous_motion,
            cache=cache,
            # verbose=True
        )

        if verbose:
            logging.debug("keymap: {}, error: {}".format(impulse, error))

        return modified_mapping, error

    def evaluate_error(
        self,
        controller,
        mappings,
        class_name,
        detected_conditions=[],
        best_params=[],
        window_size=WINDOW_SIZE,
        continuous_motion=True,
        class_percentage_moved=0,
        cache=None,
        verbose=False
    ):
        """Get error for single class and its hypothesized controller-action_set pair.

        Args:
            controller ([type]): [description]
            mappings ([type]): [description]
            base_theory ([type]): [description]
            class_name ([type]): [description]
            state_action_history ([type]): [description]

        Returns:
            float: [description]
        """
        # create ActionSet
        action_set = ActionSet(mappings)

        # assign ActionSet to class
        name = str(hashlib.sha1(str(class_name)).hexdigest())
        node = self.dfs(class_name)
        node["props"]["actionset"] = {"name": name, "params": []}

        for action_set_attempt in action_set.serialize(name, node):
            self.set_action_set(name, action_set_attempt)
            reset_theory(self.base_theory, self.state_action_history)
            error, controller_params, timestep_to_error = self.find_best_controller_params(
                class_name,
                controller,
                action_set,
                window_size,
                detected_conditions,
                best_params,
                continuous_motion=continuous_motion,
                cache=cache,
                verbose=verbose
            )

            # ERROR_CONST = 0.70
            # if controller.name == None:
            #     none_error_prior = (ERROR_CONST * class_percentage_moved)
            #     error += none_error_prior
            #     logging.debug("Class NAME: {}".format(class_name))
            #     logging.debug("None prior = {}".format(none_error_prior))

            return error, controller_params, timestep_to_error

    def evaluate_candidate_controllers(
        self,
        class_name,
        detected_conditions=[],
        class_percentage_moved=0,
        custom_controller_lib=None,
        cache=None,
        verbose=True
    ):
        # Mutate controllers with custom parameters found
        # in class descriptions (i.e. cooldown)
        modified_controller_library = self.mutate_controller_library(class_name, custom_controller_lib=custom_controller_lib)

        # iterate over available controllers
        for controller in modified_controller_library: # Walker(down), [C, K]
            reusable_keys = {}  # keymap cache

            if verbose:
                logging.debug('Controller: {}'.format(controller.name))

            # iterate over controllers's available action set (names)
            for action_set_name in controller.action_sets: # C: ["LR", "UD", "LRS",...]
                action_set = ACTION_SET_LIBRARY[action_set_name] # get action set object
                actionset_best_mapping = []
                action_set_action_space = set()

                if verbose:
                    logging.debug("ActionSet: {}, continuous_motion: {}".format(action_set_name, action_set.continuous_motion))

                # iterate over mappings in action set.
                for mapping in action_set.mappings: # Mapping1: ('LEFT', (a_x, a_y))
                    key_name = mapping.inputs[0] # LEFT
                    key_code = KEY_CODES[key_name] # VGDL key code
                    action_set_action_space.add(key_code)

                # skip Keyboard controller if action set doesn't include at least one of the actions taken in the SAH
                sah_actions_space = set([s[1] for s in self.state_action_history])
                empty_intersection = len(sah_actions_space.intersection(action_set_action_space)) == 0
                if 'Keyboard' in str(controller.name) and empty_intersection:
                    continue

                # get impulse candidates
                key_codes = [KEY_CODES[m.inputs[0]] for m in action_set.mappings]
                candidates = self.find_keymap_candidates(class_name, key_codes, action_set_name)
                magnitudes = [dx+dy for dx,dy in candidates]

                # eliminate asymmetric impulse candidates
                # candidates = [c for i,c in enumerate(candidates) if magnitudes[i] > 0 and -magnitudes[i] in magnitudes]
                candidates = list(set([(abs(a), abs(b)) for (a,b) in candidates]))

                # find best symmetric candidate pair
                best_error = float("inf")
                best_modified_mapping = None
                for impulse in candidates:
                    modified_mapping, error = self.find_best_keymap(
                        controller,
                        action_set,
                        impulse,
                        class_name,
                        action_set_name,
                        cache=cache,
                        verbose=True
                    )

                    if error < best_error:
                        best_modified_mapping = modified_mapping
                        best_error = error

                if best_modified_mapping != None:
                    actionset_best_mapping += best_modified_mapping

                # skip empty controller
                if controller.name != None and len(actionset_best_mapping) == 0:
                    if verbose:
                        logging.debug("Ignore(empty action set) - CONTROLLER: {}, action set name: {}".format(controller.name, action_set_name))
                        logging.debug("~"*50)
                    continue

                # HACK: adding mapping of SPACE to set Velocity (0,0)
                if not action_set.continuous_motion:
                    actionset_best_mapping.append(
                        Mapping("SPACE", Action("NoOp"), press_type=PressType.START)
                    )

                #----------------------------------------#
                #  HACK(JP): Hard code shooting action
                #----------------------------------------#

                # if action_set.shoot:
                #      if FLAGS.game_name == "Carnival":
                #          aux = [Constant("11"), Constant("UP"), Constant(25)]
                #      elif FLAGS.game_name == "SpaceInvaders":
                #          aux = [Constant("12"), Constant("UP"), Constant(10)]
                #      elif FLAGS.game_name == "Breakout":
                #          ball_class = "12" # of ball
                #          if ball_class in [o.name for o in self.base_theory._scene.game_objects]:
                #              aux = [Constant(ball_class), Constant("0"), Constant(-4)]
                #          else:
                #              aux = []
                #      else:
                #          aux = []

                #      if len(aux) > 0:
                #          actionset_best_mapping += [
                #              Mapping(
                #                  "SPACE",
                #                  Action(
                #                      "PlaceObjectNoOrientationWithDirection",
                #                      params=aux
                #                  ),
                #                  press_type=PressType.START
                #              )
                #          ]

                #----------------------------------------#
                #  NOTE(JP): Code block below will
                # contain functionality to avoid
                # hard coding shooting action
                #----------------------------------------#

                # Set SPACE shoot actions (ONLY FOR BULLET CLASS)
                if action_set.shoot and 'bullet_class' in self.object_classes.keys():
                    class_, vel_or_pos, direction_ = self.object_classes["bullet_class"]
                    aux = [Constant(class_), Constant(direction_), Constant(vel_or_pos)]
                    actionset_best_mapping += [
                        Mapping(
                            "SPACE",
                            Action(
                                "PlaceObjectNoOrientationWithDirection",
                                params=aux
                            ),
                            press_type=PressType.START
                        )
                    ]
                #----------------------------------------#

                # evaluate error for actionset_best_mapping
                error, controller_params, timestep_to_error = self.evaluate_error(
                    controller,
                    actionset_best_mapping,
                    class_name,
                    detected_conditions=detected_conditions,
                    continuous_motion=action_set.continuous_motion,
                    class_percentage_moved=class_percentage_moved,
                    cache=cache,
                    # verbose=True,
                )

                if verbose:
                    logging.debug("CONTROLLER: {}, params: {}, error: {}".format(controller.name, controller_params, error))
                    logging.debug("Action set: {}".format(actionset_best_mapping))
                    logging.debug("~"*50)

                # if continuous motion actionset, mutate to discrete counterpart

                # FIXME(JP): what is this we are breaking the idea of continuous motion explicitly.
                # if 'Keyboard' in str(controller.name) and action_set.continuous_motion == True:
                #     key_names = [m.inputs[0] for m in actionset_best_mapping]
                #     for key_name in key_names:
                #         actionset_best_mapping.append(
                #             Mapping(key_name, Action("SetVelocity", params=[Constant(0), Constant(0)]),press_type=PressType.END,)
                #         )

                # store controller error
                evaluation = {
                    "id": "{}.{}.{}.{}".format(controller.name, controller_params, action_set_name, hash(tuple(actionset_best_mapping))),
                    "error": error,
                    "name": controller.name,
                    "action_set_name": action_set_name,
                    "params": controller_params,
                    "mappings": actionset_best_mapping,
                }
                # save a couple of these in a pickle file so that I can test offline
                self.controller_evaluation.append(evaluation)

        return self.controller_evaluation


    # Helpers
    # ------

    def dfs(self, class_name):
        def helper(nodes):
            for node in nodes:
                if node["name"] == class_name:
                    return node

                if "children" in node and len(node["children"]):
                    rv = helper(node["children"])
                    if rv:
                        return rv

        return helper(self.base_theory.game_desc["descriptions"]["classes"])

    def mutate_controller(self, class_name, controller_name, controller_params):
        node = self.dfs(class_name)

        if controller_name is None:
            if "controller" in node["props"]:
                del node["props"]["controller"]
        else:
            node["props"]["controller"] = {
                "name": controller_name,
                "params": controller_params,
            }

    def mutate_controller_library(self, class_name, custom_controller_lib=None):
        """Mutate controller with custom parameters of class.

        Args:
            class_name (str): the name of the class.
            class_descriptions (dict, optional): perception class information.

        Returns:
            list: list of mutated controllers for class.
        ---
        TODO(JP): I need to get the class profiler here so that I can get the list of
        potential damping ratios.
        """
        mod_controller_library = []
        controller_library = select_controller_library(custom_controller_lib)

        for controller in controller_library:
            mod_controller = controller

            # None controller
            if controller.name == None:
                pass
            elif "Damping" in controller.name:
                damping_ratios = set()
                # Add the possible damping ratios from the the learned...
                damping_ratios.add(
                    self.class_descriptions[class_name]["damping_ratio_x"])
                damping_ratios.add(
                    self.class_descriptions[class_name]["damping_ratio_y"])
                damping_ratios.discard(0.0)
                # debug
                # damping_ratios = set([-0.30])

                logging.debug('damping_ratios: {}'.format(damping_ratios))
                mod_controller = Controller(
                    controller.name,
                    params=[ListPARAM(list(damping_ratios))],
                    action_sets=controller.action_sets
                )

            # Modify any type of Walker: RandomWalker, Walker(X-axis), Walker(Y-axis)
            elif "Walker" in controller.name:
                # TODO: rewrite.
                try:
                    if self.mean_cooldown:
                        try:
                            cooldown = self.cooldown_weighted_average(self.class_descriptions[class_name])
                        except AssertionError, e:
                            logging.debug('{}: Switching to taking all cooldowns since all counts are 0'.format(e))
                            cooldown = self.class_descriptions[class_name]["cooldown_params"]
                    else:
                        cooldown = self.class_descriptions[class_name]["cooldown_params"]
                except KeyError, e:
                    cooldown = set()
                cooldown = set(cooldown)
                cooldown.add(0) # HACK(JP): Add cooldown of zero to replicate calculating movement cooldown in interpolated stage.
                logging.debug('COOLDOWN: {}'.format(cooldown))
                # create mod_controller with custom cooldown
                mod_controller = Controller(
                    controller.name,
                    params=[controller.params[0], ListPARAM(list(cooldown))],
                    action_sets=controller.action_sets
                )

            # Modify any type of Chaser: RandomChaser, Chaser
            elif "Chaser" in controller.name:
                pass

            # add modified controller to library
            mod_controller_library.append(mod_controller)

        # print "inside of run_property_detection"
        # embed()

        return mod_controller_library

    def mutate_mapping(self, key_names, impulse, continuous_motion, action_set_name):
        """Add impulse parameters to mapping. Add non-continuous motion when required.
        """
        mod_mapping = []
        for key_name in key_names:
            # negative impulse value if left or down key
            dx, dy = impulse
            if key_name == 'LEFT' or key_name == 'DOWN':
                value = -dx, -dy
            else:
                value = dx, dy

            # regular move mapping
            if action_set_name[-1] == 'V':
                mod_mapping.append(
                    Mapping(
                        key_name,
                        Action("SetVelocity",
                            params=[
                                VelocityParam(sign=value[0]),
                                VelocityParam(sign=value[1])
                            ]
                        ),
                        press_type=PressType.START
                    )
                )
                mod_mapping.append(
                    Mapping(
                        key_name,
                        Action("SetVelocity",
                            params=[
                                VelocityParam(sign=value[0]),
                                VelocityParam(sign=value[1])
                            ]
                        ),
                        press_type=PressType.WHILE
                    )
                )
            else:

                # TODO(JP): this should come from class profiler.
                if FLAGS.game_name == "Pong":
                    terminal_velocity = 9., 9.
                elif FLAGS.game_name == "Breakout":
                    terminal_velocity = 6., 6.
                else:
                    terminal_velocity = 1000., 1000.

                mod_mapping.append(
                    Mapping(
                        key_name,
                        Action("ApplyImpulseLimit",
                            params=[
                                ForceParam(sign=value[0]),
                                ForceParam(sign=value[1]),
                                VelocityParam(sign=terminal_velocity[0]),
                                VelocityParam(sign=terminal_velocity[1])
                            ]
                        ),
                        press_type=PressType.START
                    )
                )

                mod_mapping.append(
                    Mapping(
                        key_name,
                        Action("ApplyImpulseLimit",
                            params=[
                                ForceParam(sign=value[0]),
                                ForceParam(sign=value[1]),
                                VelocityParam(sign=terminal_velocity[0]),
                                VelocityParam(sign=terminal_velocity[1])
                            ]
                        ),
                        press_type=PressType.WHILE
                    )
                )

                # mod_mapping.append(
                #     Mapping(
                #         key_name,
                #         Action("ApplyImpulse",
                #             params=[
                #                 ForceParam(sign=value[0]),
                #                 ForceParam(sign=value[1]),
                #                 # VelocityParam(sign=terminal_velocity[0]),
                #                 # VelocityParam(sign=terminal_velocity[1])
                #             ]
                #         ),
                #         press_type=PressType.START
                #     )
                # )

                # mod_mapping.append(
                #     Mapping(
                #         key_name,
                #         Action("ApplyImpulse",
                #             params=[
                #                 ForceParam(sign=value[0]),
                #                 ForceParam(sign=value[1]),
                #                 # VelocityParam(sign=terminal_velocity[0]),
                #                 # VelocityParam(sign=terminal_velocity[1])
                #             ]
                #         ),
                #         press_type=PressType.WHILE
                #     )
                # )


            # For non-continuous motion, add mapping for set velocity to zero when key is released.
            if not continuous_motion:
                mod_mapping.append(
                    Mapping(key_name, Action("SetVelocity", params=[Constant(0), Constant(0)]), press_type=PressType.END,)
                )

        return mod_mapping

    def set_action_set(self, name, value):
        for action_set in self.base_theory.game_desc["descriptions"]["action_sets"]:
            if action_set["name"] == name:
                action_set["mappings"] = value["mappings"]
                return

        self.base_theory.game_desc["descriptions"]["action_sets"].append(value)

    def set_best_controller(self, class_name, theory, controller_description):
        """Mutate base theory and set controller w/ action set.

        TODO: Remove SAH I don't think it's really needed.
        TODO: What to do in the case where we don't mutate a class controller because we
            didn't find any. If there is a previously assigned controller that
            will be mantained. Eventually we need to think about this scenario.
            Assigning None would be fine for now I guess, but we are not doing that now.
        """
        if controller_description == None:
            return
        # Now we have the best controller and the best actionset
        self.mutate_controller(class_name, controller_description["name"], controller_description["params"])

        # create ActionSet
        action_set = ActionSet(controller_description["mappings"])

        # create a unique hash for the controller being set.
        ordered_action_set_str = str(sorted(action_set.mappings))
        controller_description_str = str(controller_description["id"])
        name = str(hashlib.sha1(controller_description_str + ordered_action_set_str).hexdigest())

        node = self.dfs(class_name)
        node["props"]["actionset"] = {"name": name, "params": []}

        # update base theory
        for action_set_attempt in action_set.serialize(name, node):
            self.set_action_set(name, action_set_attempt)
            reset_theory(theory, self.state_action_history)

    def cooldown_weighted_average(self, class_description):
        """computes the weighted average of cooldown values
        """
        def reject_outliers(x, m=3):
            """get indices from list that are not outliers
            """
            x = np.array(x)
            if len(x) == 0:
                return [True]*len(x)
            return abs(x - np.mean(x)) < m * np.std(x)
        cooldown_counter = dict(class_description['cooldown_counter'])
        vals, weights = np.array(cooldown_counter.keys()), np.array(cooldown_counter.values())

        if None in vals:
            i = int(np.where(vals == None)[0])
            vals = np.delete(vals, i)
            weights = np.delete(weights, i)

        no_outliers_idx = reject_outliers(vals)
        vals, weights = vals[no_outliers_idx], weights[no_outliers_idx]

        assert sum(weights) != 0

        return [sum(vals[i] * weights[i] for i in range(len(vals))) / sum(weights)]


def select_controller_library(custom):
    if custom == "bullet_class":
        return BULLET_CONTROLLER_LIBRARY
    # elif custom == "agent_class":
    #     raise NotImplementedError
    # elif custom == "ball_class":
    #     raise NotImplementedError
    else:
        return CONTROLLER_LIBRARY

#####################
#                   #
#        Main       #
#                   #
#####################


def main(argv):
    pass

if __name__ == "__main__":
    app.run(main)
