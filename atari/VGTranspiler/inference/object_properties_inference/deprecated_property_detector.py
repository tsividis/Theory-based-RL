"""
property_detector.py
-----
Main API to detect properties, action sets and controllers for each class using a
window of the state action history.
"""

# Standard library
import copy
from copy import deepcopy
import hashlib
# from inference.detection_inference.condition_detectors import collision
import pickle
import time
from collections import deque

# Third Party
# from absl import app
from absl import flags
from absl import logging
from IPython import embed
import ipdb
import numpy as np
from pprint import pprint

# Local
from controller_search import ControllerSearch
from controller_search import (
    get_leaf_class_names,
    reset_theory,
)
from controller_search_structures import ActionSet
from inference.join_game_description import (
    join_game_descriptions, join_classes, join_action_sets
)
# from inference.load_theory import update_missing_classes_in_theory
from load_theory import load_theory_blank
# from physics_optimizer import AnalyticalGradientOptimizer, PARAMS
from mass_calculation import run_mass_calculation



FLAGS = flags.FLAGS

if __name__ == "__main__":
    flags.DEFINE_string("replay", None, "Path to replay file.", short_name="r")


def did_class_move(class_name, state_action_history):
    """
    We count the number of objects of a certain class that move in the SAH. Then, we
    divide that count between the number of states where an object of the class
    was present.

    I
    """
    # HACK(GENERAL: Hard coding - should be altered if screen size changes?)
    MOVEMENT_THRESHOLD = 0.10
    last_position = {}
    moves = 0
    num_observed_objects = 0
    states_with_object_from_class = False
    count = 0


    for state, action in state_action_history:
        for instance_id, instance_state in state["instances"].iteritems():
            if instance_state["name"] != class_name:
                continue
            num_observed_objects += 1
            states_with_object_from_class = True

            current_position = instance_state["position"]

            if instance_id in last_position.keys():
                if last_position[instance_id] != current_position:
                    moves += 1

            last_position[instance_id] = current_position

        if states_with_object_from_class:
            count += 1
        states_with_object_from_class = False

    if count > 0:
        percent_moved = min(float(moves) / count, 1.0)
    else:
        percent_moved = 0.0

    logging.info("DID CLASS MOVE: {} := {}".format(class_name, percent_moved))

    class_movement = {
        "did_class_move": percent_moved > MOVEMENT_THRESHOLD,
        "class_percentage_moved": percent_moved,
    }

    return class_movement


def make_static(theory, class_name):
    logging.info("MAKE STATIC: {}".format(class_name))
    classes = theory.game_desc["descriptions"]["classes"]

    for clazz in classes:
        if clazz["name"] == class_name:
            if "mass" in clazz["props"]:
                del clazz["props"]["mass"]
            clazz["props"]["body"] = {"params": [], "name": "Static"}


def make_non_static(theory, class_name):
    """
    """
    logging.info("MAKE NON-STATIC: {}".format(class_name))
    classes = theory.game_desc["descriptions"]["classes"]

    for clazz in classes:
        if clazz["name"] == class_name:
            if "mass" not in clazz["props"].keys():
                clazz["props"]["mass"] = 1
            clazz["props"]["body"] = {"params": [], "name": "Dynamic"}


def decide_masks_again(theory, init_guess, final_guess):
    """remove properties from final guess that haven't been optimized since
    the beginning
    """
    solid_classes = final_guess.keys()
    class_names = init_guess.keys()

    for class_ in class_names:
        if init_guess[class_] == final_guess[class_]:
            # if errors have been same its not a solid class
            solid_classes.remove(class_)

    # modify theory class descriptions
    classes = theory.game_desc['descriptions']['classes']
    for class_ in classes:
        class_['props']['mask'] = 15 if class_['name'] in solid_classes else 0

    return solid_classes


def choose_classes_to_omit():
    """Choose subset of classes to omit in inference.
    """
    objects_to_omit = []
    objects_to_omit.append("999")  # Default class for objects. # HACK(JP): Link this to a hyperparameters somewhere
    objects_to_omit.append("-1")  # EOS: horizontal object
    objects_to_omit.append("-2")  # EOS: vertical object
    objects_to_omit.append("-3")  # EOS: horizontal object
    objects_to_omit.append("-4")  # EOS: vertical object
    # objects_to_omit.append("2")
    # objects_to_omit.append("3")
    # objects_to_omit.append("0")
    # objects_to_omit.append("1")
    # objects_to_omit.append("4")
    return objects_to_omit


def init_prop(theory, param, class_name):
    space = theory.scene._lexicon.properties[param].space
    l = space._l
    r = space._r
    val = (l+r)/2

    # # NOTE(JP): setting mass to 1 across games.
    # val = 1.0

    theory_object = [c for c in theory.game_desc['descriptions']['classes'] if c['name'] == class_name][0]
    theory_object['props']['mass'] = val
    return val


def get_solid_classes(detected_conditions):
    """get classes whose instances participate in physics collisions
    """
    logging.debug("===========================")
    logging.debug("PHYSICS COLLISIONS DETECTED BEFORE SOLID CLASS DETECTION")
    solid_classes = []
    for t in range(len(detected_conditions)):
        collision_conditions = [dc for dc in detected_conditions[t] if "Collision" in str(dc.name)]
        if collision_conditions != []:
            pass
            # HACK(JP): Log the collisions at every step.
            # logging.debug("t={}: {}".format(t, collision_conditions))
        for dc in detected_conditions[t]:
            if dc.name != 'PhysicsCollision':
                continue
            class_1 = dc.params[0].class_name
            class_2 = dc.params[1].class_name
            solid_classes.append(str(class_1))
            solid_classes.append(str(class_2))
    logging.debug("============================")
    EOS_classes = ["-1", "-2", "-3", "-4"]
    solid_classes = set(solid_classes) - set(EOS_classes)
    solid_classes.add("-2002")
    solid_classes.add("-2003")
    return list(solid_classes)


def print_controller_details(option, rank='best'):
    if option[rank] == None:
        print "class: {}, controller: {}".format(option['class_name'], None)
        return

    desc = option[rank]

    logging.info('class: {}, controller: {}, actionset: {} params: {} error: {}\nmappings: {}\n'.format(
        option['class_name'],
        desc['name'],
        desc['action_set_name'],
        desc['params'],
        desc['error'],
        desc['mappings'],
    ))

# COPIED FROM controller_search.py


def set_controller(theory, class_name, controller_description):
    """Mutate base theory and set controller w/ action set.
    """
    if controller_description == None:
        return

    # Now we have the controller and the actionset
    mutate_controller(theory, class_name, controller_description["name"], controller_description["params"])

    # create ActionSet
    action_set = ActionSet(controller_description["mappings"])
    name = str(hashlib.sha1(str(class_name)).hexdigest())
    node = dfs(theory, class_name)
    node["props"]["actionset"] = {"name": name, "params": []}

    # update base theory
    for action_set_attempt in action_set.serialize(name, node):
        set_action_set(theory, name, action_set_attempt)


def mutate_controller(theory, class_name, controller_name, controller_params):
    node = dfs(theory, class_name)

    if controller_name is None:
        if "controller" in node["props"]:
            del node["props"]["controller"]
    else:
        node["props"]["controller"] = {
            "name": controller_name,
            "params": controller_params,
        }


def dfs(theory, class_name):
    def helper(nodes):
        for node in nodes:
            if node["name"] == class_name:
                return node

            if "children" in node and len(node["children"]):
                rv = helper(node["children"])
                if rv:
                    return rv

    return helper(theory.game_desc["descriptions"]["classes"])


def set_action_set(theory, name, value):
    for action_set in theory.game_desc["descriptions"]["action_sets"]:
        if action_set["name"] == name:
            action_set["mappings"] = value["mappings"]
            return

    theory.game_desc["descriptions"]["action_sets"].append(value)


def filter_classes_with_low_observations(state_action_history, candidate_classes, required_ratio=.05):
    """Filter class with a low number of observations in the state action history.

    TODO(JP): The default value of required_ratio is not tuned.
    """
    filtered_classes = []
    required_count_per_class = len(state_action_history) * required_ratio

    for class_name in candidate_classes:
        object_count = count_objects_in_sah(state_action_history, class_name)
        if object_count >= required_count_per_class:
            filtered_classes.append(class_name)
        else:
            logging.info(
                "Not enough observations for class {}: {} obs".format(
                    class_name,
                    object_count
                )
            )

    # Don't omit bullet class because of low observations.
    if "600" in candidate_classes:
        set_filtered_classes = set(filtered_classes)
        set_filtered_classes.add("600")
        filtered_classes = list(set_filtered_classes)

    return filtered_classes


def count_objects_in_sah(state_action_history, class_name):
    count = 0
    for state, _ in state_action_history:
        for _, obj in state["instances"].iteritems():
            if str(obj["name"]) == class_name:
                count += 1
    return count

def update_masks(solid_classes, theory):
    """Update masks for objects that are solid.
    """
    logging.info("SOLID CLASSES: {}".format(solid_classes))
    classes = theory.game_desc["descriptions"]["classes"]
    for clazz in classes:
        if clazz["name"] in solid_classes:
            if "mass" not in clazz["props"].keys():
                clazz["props"]["mass"] = 1
            clazz["props"]["mask"] = 15
            clazz["props"]["elasticity"] = 1
            clazz["props"]["body"] = {"params": [], "name": "Dynamic"}

def remove_colliding_objects(sah, detected_conditions):
    """Remove colliding object from sah so that they don't add noise no controller learning.

    The SAH doesn't have the most recent detected conditions because they are computed every 30 steps.
    """
    for state, _ in sah:
        if state["timestep"] in detected_conditions.keys():
            for c in detected_conditions[state["timestep"]]:
                if c.name == "Collision":
                    logging.debug("Collision: {}".format(c))
                    for obj_id in c.objects:
                        if obj_id in state["instances"].keys():
                            del state["instances"][obj_id]


def remove_agent_in_frozen_states(sah, object_classes, **kwargs):
    """Remove the agent object in the state action history.
    """
    agent_class = object_classes['agent_class'] if 'agent_class' in object_classes else None

    if agent_class == None:
        return

    for state, _ in sah:
        if state["agent_frozen"]:
            for obj_id, obj in state["instances"].iteritems():
                if obj["name"] == agent_class:
                    logging.info("Deleted agent object from working SAH.")
                    del state["instances"][obj_id]


class PropertyDetector(object):
    def __init__(
        self,
        initial_sah=[],
        class_descriptions={},
        detected_conditions=[],
        recalculate_steps=20,
        consider_steps=100,
        class_ids=[],
        enforce_single_keyboard=False,
        mean_cooldown=True,
        object_classes={},
        best_theory=None,
        metacontroller=None,
    ):
        """Initializes the property detector API.

        Args:
            initial_sah: An initial state action history.
            recalculate_steps: Number of steps take after which to recalculate.
                properties.
            consider_steps: Number of past steps to consider.
            class_ids(list(str)): list of class_ids to perform controller search on. If empty list, performs on all classes
            (DEP)enforce_single_keyboard (bool): if controller search should be constrained to choose only one keyboard controller
            mean_cooldown

        -----
        TODO: mean_cooldown shouldn't be here it should go inside controller search.
        """

        self.sah = []
        for element in initial_sah:
            self.sah.append(element)

        self.class_descriptions = class_descriptions
        self.detected_conditions = detected_conditions
        self.recalculate_steps = recalculate_steps
        self.consider_steps = consider_steps
        self.best_theory = best_theory
        self.best_keyboard_controller_ever = {}
        if best_theory == None:
            self.best_theory, _ = load_theory_blank(
                self.sah,
                solid_classes=get_solid_classes(self.detected_conditions)
            )
        self.steps_since_last_compute = 0
        self.class_ids = class_ids
        self.enforce_single_keyboard = enforce_single_keyboard
        self.mean_cooldown = mean_cooldown
        self.object_classes = object_classes
        self.metacontroller = metacontroller
        self.classes_that_move = set()
        self.class_movement = {}
        self.working_class_movement = {}
        self.solid_classes = []
        self.classes_to_controller_errors = {}
        self.best_class_controller = {} # stores last 2 controller_descs chosen for each class

    def get_solid_classes(self):
        return self.solid_classes

    def get_steps_since_last_compute(self):
        return self.steps_since_last_compute

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    def set_class_descriptions(self, class_descriptions):
        self.class_descriptions = class_descriptions

    def step(self, state, action, best_theory, object_classes):
        """Add new step to the property detector.
        """
        self.steps_since_last_compute += 1
        self.object_classes = object_classes
        self.sah.append((state, action))

        if self.steps_since_last_compute >= self.recalculate_steps:
            new_theory = self.recalculate()
            self.update_best_theory(new_theory)
            self.steps_since_last_compute = 0

        return self.best_theory

    def update_best_theory(self, new_theory):
        if self.best_theory == None:
            self.best_theory = new_theory

        old_game_desc = self.best_theory.game_desc
        new_game_desc = new_theory.game_desc

        join_classes(old_game_desc, new_game_desc)
        join_action_sets(old_game_desc, new_game_desc)
        self.best_theory.game_desc = old_game_desc
        self.best_theory._scene = None  # Required to re-initialization of scene.

    def recalculate(self, classes_of_interest=[]):
        """Update best_theory with class properties inferred from empirical evidence (SAH).

        For each class we will infer the following properties.
            1. Controller w/ ActionSet and parameters.
            3. Physics properties.

        ---
        TODO(JP): Modularize this function further.
        """
        # exit if no sah
        if len(self.sah) == 0:
            return

        # generate working sah: build_working_sah()
        _working_sah = self.sah if len(self.sah) < self.consider_steps else self.sah[-self.consider_steps:]
        working_sah = deepcopy(_working_sah)
        remove_colliding_objects(working_sah, self.detected_conditions)
        remove_agent_in_frozen_states(working_sah, self.object_classes)

        # get solid class info from detected conditions
        solid_classes = get_solid_classes(self.detected_conditions)
        self.solid_classes = solid_classes


        # load empty theory with classes found in sah
        # theory, sah = load_theory_blank(self.sah, solid_classes=solid_classes)

        # NOTE(JP): We are currently changing theory in-place.
        theory = self.best_theory.copy()
        update_masks(solid_classes, theory)

        # NOTE(JP): should I add the constraint in the considered states?
        #   Make a list of the classes that we've historically seen that move.
        #   Make sure that we don't make any of those classes a static class.

        classes_to_omit = choose_classes_to_omit()
        logging.debug('classes to omit: {}'.format(classes_to_omit))

        # Make a function: determine_which_classes_move()
        # ----
        self.working_classes_that_move = set()
        for class_name in get_leaf_class_names(theory):
            # Did class moved in Complete SAH
            self.class_movement[class_name] = did_class_move(class_name, self.sah)
            if class_name not in classes_to_omit and self.class_movement[class_name]["did_class_move"]:
                self.classes_that_move.add(class_name)
            # Did class moved in WORKING SAH
            self.working_class_movement[class_name] = did_class_move(class_name, working_sah)
            if class_name not in classes_to_omit and self.working_class_movement[class_name]["did_class_move"]:
                self.working_classes_that_move.add(class_name)

        logging.debug("class_movement")
        logging.info(self.class_movement)

        logging.debug("working_classes_that_move")
        logging.info(self.working_class_movement)

        # FIXME(JP): [REFACTOR] write a function to set this value properly...
        self.metacontroller.planner_consistency.classes_that_move = self.classes_that_move

        # find_candidate_classes
        # -----
        candidates_classes_that_move = list(self.working_classes_that_move.intersection(self.classes_that_move))
        candidates_classes_with_enough_obs = filter_classes_with_low_observations(working_sah, candidates_classes_that_move)
        # FIXME(JP): [REFACTOR] write a function to wrap this call inside of metacontroller...
        candidate_classes = self.metacontroller.controller_consistency.get_classes_for_controller_search(candidates_classes_with_enough_obs)

        # HACK(): Add agent and bullets to classes we want to run controller search for.
        if True: #random.randint(0, 1) == 0:
            set_of_candidate_classes = set(candidate_classes)
            if "500" in candidates_classes_that_move:
                set_of_candidate_classes.add("500")
            if "600" in candidates_classes_that_move:
                set_of_candidate_classes.add("600")
            candidate_classes = list(set_of_candidate_classes)

        # Configure class static vs not static property
        # adjust_class_movement_properties()
        # ------
        for clazz in candidate_classes:
            make_non_static(theory, clazz)

        # Make non-moving stuff static.
        static_classes = []
        for class_name in get_leaf_class_names(theory):
            if class_name not in self.classes_that_move and not self.class_movement[class_name]["did_class_move"]:
                static_classes.append(class_name)

        logging.debug('static classes: {}'.format(static_classes))
        for clazz in static_classes:
            make_static(theory, clazz)

        # NOTE(JP): Used when we Rerun CS for a specific set of classes.
        # limit controller search to a subset of classes. Efficient testing.
        if classes_of_interest != []:
            candidate_classes = classes_of_interest #[c for c in classes_of_interest if c in candidates_classes_with_enough_obs]

        logging.debug('candidate classes: {}'.format(candidate_classes))

        # Configure class solid vs non-solid property
        # -----
        # non solid classes
        non_solid_classes = [i for i in candidate_classes if i not in solid_classes]

        # NOTE(JP): Start joint-search with most colliding class. why?
        # some requirements for joint search
        if solid_classes:
            clazz = self.most_colliding_class(solid_classes)
        else:
            if candidate_classes:
                clazz = candidate_classes[0]
                non_solid_classes.pop(0)


        self.optimized_classes = []
        self.votes = dict([(c, 0) for c in solid_classes])

        # init controller search
        controller_search = ControllerSearch(
            theory,
            working_sah,
            self.class_descriptions,
            mean_cooldown=self.mean_cooldown,
            object_classes=self.object_classes
        )

        # NOTE(JP):
        # class to custom lib is the way we add the inductive bias of limitting the
        # controller library for specific types of objects. For example, we limit
        # the controller library for the bullet class to Walkers.
        class_to_custom_lib = {v[0]:k for k, v in self.object_classes.iteritems()}

        # start joint search for controller + mass
        best_controllers = []
        # NOTE(JP): This feels like should be inside of controller search. It's the
        # final layer of controller search.
        self.classes_to_candidate_controllers = {}

        # initialize new classes in best class controllers
        for c in candidate_classes:
            if c not in self.best_class_controller:
                self.best_class_controller[c] = deque(maxlen=2)

        # Run joint search: mass & controller
        # ----
        while True:
            logging.debug('%'*50)
            logging.debug("JOINT SEARCH ON: {}".format(clazz))
            logging.debug('%'*50)

            if clazz in candidate_classes:

                # run property search: mass
                # ----
                if self.optimized_classes == []:
                    mass = init_prop(theory, 'mass', clazz)
                    logging.info('MASS OF {}: {}'.format(clazz, mass))
                else:
                    mass = run_mass_calculation(self.sah, clazz, self.optimized_classes, self.detected_conditions, theory)

                from inference import experience_replay
                experience_replay.HAS_ER_BEEN_RUN = False

                class_custom_controller_lib = class_to_custom_lib[clazz] if clazz in class_to_custom_lib else None

                # run controller search
                # ----
                best_controller_desc, second_best_controller_desc, class_to_candidate_controllers = controller_search.run_controller_search(
                    clazz,
                    detected_conditions=self.detected_conditions,
                    class_percentage_moved=self.class_movement[clazz]["class_percentage_moved"],
                    custom_controller_lib=class_custom_controller_lib
                )

                # if no best controller, remove class from candidates and increment n_selections of old controller
                if best_controller_desc == None:
                    candidate_classes.remove(clazz)
                    if clazz in self.best_class_controller and len(self.best_class_controller[clazz]) != 0 and 'n_selections' in self.best_class_controller[clazz][-1]:
                        self.best_class_controller[clazz][-1]['n_selections'] += 1
                else:
                    self.best_class_controller[clazz].append(best_controller_desc)
                    self.classes_to_candidate_controllers.update(class_to_candidate_controllers)

                    if 'Keyboard' in str(best_controller_desc['name']):
                        best_controllers.append({
                            'class_name': clazz,
                            'best': best_controller_desc,
                            'second': second_best_controller_desc
                        })

            else:
                if clazz in self.best_class_controller and len(self.best_class_controller[clazz]) != 0 and 'n_selections' in self.best_class_controller[clazz][-1]:
                    self.best_class_controller[clazz][-1]['n_selections'] += 1

            # update votes and select next class
            self.optimized_classes.append(clazz)
            if clazz in solid_classes:
                self.update_votes(clazz)

            if solid_classes and sum(self.votes.values()) != 0:
                clazz = max(solid_classes, key=lambda c: self.votes[c])
            else:
                # optimize non-solid classes if all votes are 0
                if set(self.optimized_classes).issubset(set(solid_classes)) and len(solid_classes) > len(self.optimized_classes):
                    clazz = list(set(solid_classes) - set(self.optimized_classes))[0]
                elif len(non_solid_classes) > 0:
                    clazz = non_solid_classes.pop(0)
                else:
                    break

        # Normalize controller errors and select best controller.
        self.normalize_controller_candidate_errors()
        self.update_classes_to_controller_errors()
        keyboard_options = self.optimize_best_controllers(controller_search, theory, classes_of_interest)

        # enforce single keyboard constraint
        # ----
        logging.info('DEBUG LOG FOR KEYBOARD ENFORCEMENT\n')
        logging.info('KEYBOARD OPTIONS: {}\n\nBEST KEYBOARD CONTROLLER EVER: {}\n\n'.format(keyboard_options, self.best_keyboard_controller_ever))

        if len(keyboard_options) + int(self.best_keyboard_controller_ever != {}) > 1:
            logging.info('ENFORCING SINGLE KEYBOARD')
            self.best_keyboard_controller_ever = self.enforce_single_keyboard_controller(
                theory,
                keyboard_options,
                candidate_classes,
                self.best_keyboard_controller_ever,
                self.class_descriptions
            )

        elif len(keyboard_options) == 1 and self.best_keyboard_controller_ever == {}:
            # if there's just one keyboard, it should be the best
            self.best_keyboard_controller_ever = keyboard_options[0]

        elif len(keyboard_options) == 0 and self.best_keyboard_controller_ever != {} and classes_of_interest == []:
            if self.best_keyboard_controller_ever['class_name'] in candidate_classes:
                # CS was run on old best keyboard class but non-keyboard controller assigned
                self.best_keyboard_controller_ever = {}
            else:
                self.best_keyboard_controller_ever["best"]["n_selections"] += 1

        reset_theory(theory, working_sah)

        return theory

    def run_joint_search(self):
        """TODO(JP): Run controller+mass search
        """
        raise NotImplementedError

    def run_keyboard_enforcement(self):
        """TODO(JP): Enforce a single keyboard across classes.
        """
        raise NotImplementedError

    def run_mass_search(self):
        """TODO(JP): Run mass search for a class.
        """
        raise NotImplementedError

    def enforce_single_keyboard_controller(
        self,
        theory,
        keyboard_options,
        candidate_classes,
        best_keyboard_controller_ever,
        class_descriptions
    ):
        """
        TODO (JP): This function is confusing we have to eventually give a detailed
        explanation of what is going on.

        Args:
            theory ([type]): [description]
            keyboard_options ([type]): [description]
            candidate_classes ([type]): [description]
            best_keyboard_controller_ever ([type]): [description]
            class_descriptions ([type]): [description]

        Returns:
            dict: contains the description for the best controller.
        """
        # consider best every KB controller only if non empty and KB hasn't been
        # chosen this time for the same class
        if best_keyboard_controller_ever != {}:
            if best_keyboard_controller_ever['class_name'] not in candidate_classes:
                logging.info("$"*35)
                logging.info("old best_keyboard_controller_ever:")
                print_controller_details(best_keyboard_controller_ever, 'best')
                logging.info("$"*35)
                best_keyboard_controller_ever["best"]["n_selections"] += 1
                keyboard_options.append(best_keyboard_controller_ever)

        # NOTE(JP): Add prior that favors controllers who have appeared in most frames.
        # The prior is incorporated by dividing the error by the percentage of of the class
        # appearance in the game.
        # for controller in keyboard_options:
        #     aux = class_descriptions[controller['class_name']]["perc_class_presence_in_game"]
        #     modifier = 1.0 / aux if aux > 0 else 1e6
        #     controller['best']['mod_error'] = np.mean(controller['best']['normalized_error']) * modifier

        # while finding best keyboard, place highest priority on evidence i.e. a low evidence
        # controller cannot beat a high evidence one even if its error is lower
        # if both have low evidence, then don't switch; only increment n_selections of best_ever
        evidence_keyboard_options = [c for c in keyboard_options if c['best']['n_selections'] >= 2]
        if evidence_keyboard_options != []:
            best_keyboard_controller = max(
                evidence_keyboard_options,
                key = lambda x: x['best']['composite_score']
            )

            logging.info("-"*35)
            logging.info("BEST KEYBOARD: (BEST CONTROLLER WITH ENOUGH EVIDENCE)")
            print_controller_details(best_keyboard_controller, 'best')
            logging.info("-"*35)
        else:
            if best_keyboard_controller_ever != {} and best_keyboard_controller_ever["class_name"] not in candidate_classes:
                # stick to same class
                best_keyboard_controller = best_keyboard_controller_ever
                logging.info("-"*35)
                logging.info("BEST KEYBOARD: (NO EVIDENCE FOR ANY CLASS + STICK TO OLD BEST KEYBOARD)")
                print_controller_details(best_keyboard_controller, 'best')
                logging.info("-"*35)
            else:
                best_keyboard_controller = max(
                    keyboard_options,
                    key = lambda x: x['best']['composite_score']
                )
                logging.info("-"*35)
                logging.info("BEST KEYBOARD: (NO EVIDENCE FOR ANY CLASS + PICK KEYBOARD WITH LOWEST ERROR)")
                print_controller_details(best_keyboard_controller, 'best')
                logging.info("-"*35)


        # set second best controllers for all other classes
        for bc in keyboard_options:
            if bc['class_name'] != best_keyboard_controller['class_name']:
                logging.info("Controller not selected as KEYBOARD:")

                # update best class controller
                if bc['class_name'] not in candidate_classes:
                    self.best_class_controller[bc['class_name']].append(bc['second'])
                else:
                    self.update_class_controller(bc['class_name'], bc['second'])

                set_controller(theory, bc['class_name'], bc['second'])
                print_controller_details(bc, 'second')

        return best_keyboard_controller

    def filter_classes(self, state_action_history, classes_that_move):
        """Filter classes that:
            (1) Have low observations
            (2) Consistency location error is below a threshold.
        """
        candidate_classes = filter_classes_with_low_observations(state_action_history, classes_that_move)
        candidate_classes = self.metacontroller.controller_consistency.get_classes_for_controller_search(candidate_classes)
        return candidate_classes

    def most_colliding_class(self, solid_classes):
        """pick first class to optimize"""
        EOS_classes = ["-1", "-2", "-3", "-4"]
        self.collision_dict = dict([(c, []) for c in solid_classes])

        # populate collision dict
        for t in range(len(self.detected_conditions)):
            for dc in self.detected_conditions[t]:
                if dc.name != 'PhysicsCollision':
                    continue
                class_1 = str(dc.params[0].class_name)
                class_2 = str(dc.params[1].class_name)
                if class_1 in EOS_classes or class_2 in EOS_classes:
                    continue
                self.collision_dict[class_1].append(class_2)
                self.collision_dict[class_2].append(class_1)

        # most colliding class is first class
        first_class = max(
            solid_classes,
            key=lambda c: len(self.collision_dict[c])
        )

        return first_class

    def update_votes(self, clazz):
        for c in self.votes.keys():
            if c in self.optimized_classes:
                self.votes[c] = 0
                continue
            self.votes[c] += self.collision_dict[clazz].count(c)

    def optimize_best_controllers(self, controller_search, theory, classes_of_interest):
        """Assign candidate controller with min normalized error each class.
        """
        # If classes of interest is populated it means we are rerunning CS for specific classes
        if len(classes_of_interest) > 0:
            return []

        keyboard_options = []
        for class_name, class_candidate_controllers in self.classes_to_candidate_controllers.iteritems():
            best_controller_description = self.get_best_controller_for_class(class_name)
            self.update_class_controller(class_name, best_controller_description)

            if "Keyboard" in str(best_controller_description["name"]):
                logging.debug("BEST CONTROLLER FOR CLASS {} IS KEYBOARD".format(class_name))
                second_controller_description = self.get_best_nonkeyboard_controller_for_class(class_name)
                keyboard_options.append({
                    "class_name": class_name,
                    "best": best_controller_description,
                    "second": second_controller_description,
                })

            controller_search.set_best_controller(class_name, theory, best_controller_description)

        return keyboard_options

    def update_class_controller(self, class_name, controller_desc):
        self.best_class_controller[class_name][-1] = controller_desc

    def normalize_controller_candidate_errors(self, ):
        errors = []
        for _, class_candidate_controllers in self.classes_to_candidate_controllers.iteritems():
            for candidate_controller in class_candidate_controllers:
                errors.append(candidate_controller["error"])

        mean = np.mean(errors)
        std = np.std(errors)

        for _, class_candidate_controllers in self.classes_to_candidate_controllers.iteritems():
            for candidate_controller in class_candidate_controllers:
                candidate_controller["normalized_error"] = (candidate_controller["error"] - mean) / std

    def update_classes_to_controller_errors(self):
        for class_id, candidate_controllers in self.classes_to_candidate_controllers.items():
            if class_id not in self.classes_to_controller_errors.keys():
                self.classes_to_controller_errors[class_id] = {}

            candidate_controllers = self.copy_constraint_controller_space_for_class(class_id)
            # find the best controller in current CS run
            best_current_controller_id = min(
                candidate_controllers,
                key = lambda controller: controller["error"]
            )['id']

            for controller in candidate_controllers:
                if controller['id'] not in self.classes_to_controller_errors[class_id].keys():
                    # TODO(JP): we should be initializing the keys: n_selections.
                    # We can't because there is an if statement that uses the fact that
                    # the field is not in the dict (messy).
                    self.classes_to_controller_errors[class_id][controller['id']] = {
                        "composite_score": 0.0
                    }

                self.classes_to_controller_errors[class_id][controller['id']]['controller_description'] = controller

                if not 'errors' in self.classes_to_controller_errors[class_id][controller['id']].keys():
                    self.classes_to_controller_errors[class_id][controller['id']]['errors'] = []
                    self.classes_to_controller_errors[class_id][controller['id']]['normalized_errors'] = []

                self.classes_to_controller_errors[class_id][controller['id']]['errors'].append(controller['error'])
                self.classes_to_controller_errors[class_id][controller['id']]['normalized_errors'].append(controller['normalized_error'])

                # if n_selections is not a key => this controller has never been a candidate.
                # else it has been and n_selections denotes how many times its had the lowest experience replay error
                if 'n_selections' not in self.classes_to_controller_errors[class_id][controller['id']]:
                    self.classes_to_controller_errors[class_id][controller['id']]['n_selections'] = 0
                if controller['id'] == best_current_controller_id:
                    self.classes_to_controller_errors[class_id][controller['id']]['n_selections'] += 1

            # Rank controllers
            # -----

            total_number_of_cs_runs = 0
            for _, cont in self.classes_to_controller_errors[class_id].iteritems():
                if "n_selections" in cont.keys():
                    total_number_of_cs_runs += cont["n_selections"]

            for _, controller in self.classes_to_controller_errors[class_id].iteritems():
                if "n_selections" in controller.keys():
                    controller["composite_score"] = self.calculate_controller_score(controller, total_number_of_cs_runs)

    def calculate_controller_score(self, controller, total_number_of_cs_runs ):
        """calculate the composite score of a controller."""

        def calculate_likelihood(n_selections, total_number_of_cs_runs):
            """
            L(Controller) = # we picked this controller as best controller / # times we've ran controller search procedure
            """
            return float(n_selections) / float(total_number_of_cs_runs)

        def calculate_controller_prior(controller_mean_error):
            """
            P(controller) = .90^(mean_error)
            """
            mean_score_prior = .90
            return mean_score_prior ** (controller_mean_error)

        likelihood = calculate_likelihood(controller["n_selections"], total_number_of_cs_runs)
        prior = calculate_controller_prior(np.mean(controller["errors"]))
        return prior * likelihood

    def get_best_controller_for_class(self, class_name):
        """Get controller with min mean error.
        """
        class_controller_candidates = self.constraint_controller_space_for_class(class_name)

        best_controller = max(
            class_controller_candidates.values(),
            key = lambda controller: controller["composite_score"]
        )

        controller_description = best_controller["controller_description"]
        controller_description["n_selections"] = best_controller["n_selections"]
        controller_description["composite_score"] = best_controller["composite_score"]

        logging.info("$"*50)
        logging.info("Class name: {}".format(class_name))
        logging.info("Controller selected is the one with the min mean error.")
        logging.info("Available controllers: ")
        logging.info(
            {
                k:(
                    ("composite_score", c["composite_score"]),
                    ("normalized_errors", np.mean(c["normalized_errors"])),
                    ("errors", np.mean(c["errors"])),
                    ("n_selections", c["n_selections"])
                ) for k, c in class_controller_candidates.iteritems()
            }
        )

        # choose this controller if we have enough evidence
        if best_controller["n_selections"] >= 2:
            logging.info("Controller selected: (lowest error + enough evidence of {})".format(best_controller["n_selections"]))
            logging.info(controller_description)
            logging.info("$"*50)
            return controller_description

        # else, find controllers with enough evidence
        evidence_controllers = [c for c in class_controller_candidates.values() if c["n_selections"] >= 2]

        # if no class has enough evidence, don't switch unless first CS in which case pick lowest error
        if evidence_controllers == []:
            assert len(self.best_class_controller[class_name]) > 0

            if len(self.best_class_controller[class_name]) == 1:
                logging.info("Controller selected: (lowest error + not enough evidence for any controller)")
                logging.info(controller_description)
                logging.info("$"*50)
                return controller_description
            else:
                controller_description = self.best_class_controller[class_name][0]
                logging.info("Controller selected: (previous controller + not enough evidence for any controller)")
                logging.info(controller_description)
                logging.info("$"*50)
                return controller_description

        # else, pick best controller with enough evidence
        # best_evidence_controller = min(
        #     evidence_controllers,
        #     key = lambda controller: np.mean(controller["normalized_errors"])
        # )

        # else, pick best controller with the highest bayesian score
        # TODO(JP): EXPLAIN if this works
        best_evidence_controller = max(
            evidence_controllers,
            key = lambda controller: controller["composite_score"]
        )

        controller_description = best_evidence_controller["controller_description"]
        controller_description["n_selections"] = best_evidence_controller["n_selections"]
        logging.info("Controller selected: (best controller with enough evidence)")
        logging.info(controller_description)
        logging.info("$"*50)
        return controller_description

    def constraint_controller_space_for_class(self, class_name):
        """
        What we need to do here is to constraint the classes to
        # controller_errors to a specific type of controller type when
        # we need to do so. For example, Bullet and agent. Start with bullet and then
        # try bullet.

        Args:
            class_name (_type_): _description_
            controller_type (_type_): _description_

        Returns:
            dict: subset of controller parametrization to choose among.
        """
        def get_candidate_controllers_for_class(class_candidates, controller_type):
            candidates = {}
            for k, v in class_candidates.iteritems():
                if v['controller_description']['name'] == controller_type:
                    candidates[k] = v
            return candidates

        # Maps classes to concept
        class_to_custom_lib = {v[0]:k for k, v in self.object_classes.iteritems()}

        concept = None
        if class_name in class_to_custom_lib.keys():
            concept = class_to_custom_lib[class_name]

        # NOTE(JP): If the class we are looking at is either a bullet or an agent
        # then contraint the controller space to the concept's controller type.
        class_unfiltered_candidates = self.classes_to_controller_errors[class_name]
        if concept == "bullet_class": #class_name == "600": # or #get rid of this later
            logging.info("Constraining controller space for class {} to {}".format(class_name, concept))
            logging.info("Unfiltered candidates: {} candidates".format(len(class_unfiltered_candidates)))
            class_controller_candidates = get_candidate_controllers_for_class(
                class_unfiltered_candidates,
                "Walker"
            )
            logging.info("Filtered candidates: {} candidates".format(len(class_controller_candidates)))
        # elif concept == "agent_class":
        #     class_controller_candidates = get_candidate_controllers_for_class(
        #         class_unfiltered_candidates,
        #         "Keyboard"
        #     )
        else:
            class_controller_candidates = class_unfiltered_candidates

        return class_controller_candidates



    def copy_constraint_controller_space_for_class(self, class_name):
        """
        What we need to do here is to constraint the classes to
        controller_errors to a specific type of controller type when
        we need to do so. For example, Bullet and agent. Start with bullet and then
        try bullet.

        Args:
            class_name (_type_): _description_
            controller_type (_type_): _description_

        Returns:
            dict: subset of controller parametrization to choose among.
        """
        def get_candidate_controllers_for_class(class_candidates, controller_type):
            candidates = []
            for v in class_candidates:
                if v['name'] == controller_type:
                    candidates.append(v)
            return candidates

        # Maps classes to concept
        class_to_custom_lib = {v[0]:k for k, v in self.object_classes.iteritems()}

        concept = None
        if class_name in class_to_custom_lib.keys():
            concept = class_to_custom_lib[class_name]

        # NOTE(JP): If the class we are looking at is either a bullet or an agent
        # then contraint the controller space to the concept's controller type.
        class_unfiltered_candidates = self.classes_to_candidate_controllers[class_name]
        if concept == "bullet_class": #class_name == "600": # or #get rid of this later
            logging.info("Constraining controller space for class {} to {}".format(class_name, concept))
            logging.info("Unfiltered candidates: {} candidates".format(len(class_unfiltered_candidates)))
            class_controller_candidates = get_candidate_controllers_for_class(
                class_unfiltered_candidates,
                "Walker"
            )
            logging.info("Filtered candidates: {} candidates".format(len(class_controller_candidates)))
        # elif concept == "agent_class":
        #     class_controller_candidates = get_candidate_controllers_for_class(
        #         class_unfiltered_candidates,
        #         "Keyboard"
        #     )
        else:
            class_controller_candidates = class_unfiltered_candidates

        return class_controller_candidates


    def get_best_nonkeyboard_controller_for_class(self, class_name):
        """Get non-keyboard controller with second min mean error.
        """
        candidate_controllers = [c for c in self.classes_to_controller_errors[class_name].values() if "Keyboard" not in str(c["controller_description"]["name"])]
        best_controller = max(
            candidate_controllers,
            key = lambda controller: np.mean(controller["composite_score"])
        )
        best_controller_description = best_controller['controller_description']

        return best_controller_description


def build_working_sah():
    pass

#####################
#                   #
#        Main       #
#                   #
#####################

def main(argv):
    # Load state action history.
    with open(FLAGS.replay, "rb") as f:
        state_action_history = pickle.load(f)

    logging.info("Loaded SAH of length", len(state_action_history))

    detector = PropertyDetector(state_action_history)

if __name__ == "__main__":
    app.run(main)
