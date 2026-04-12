"""
property_detector.py
-----
Main API to detects physical properties and controllers for each class using a
evidence from the state action history.
"""

# Standard library
from copy import deepcopy
from collections import deque
import hashlib
from pprint import pprint

# Third Party
from absl import logging
import numpy as np

# Local
from inference.controller_search import (
    ControllerSearch,
    get_leaf_class_names,
    reset_theory,
)
from inference.load_theory import load_theory_blank
from inference.mass_calculation import run_mass_calculation
from inference.join_game_description import join_classes, join_action_sets
from inference.object_properties_inference.object_motion_dynamics_inference import (
    get_moving_classes_from_sah,
    get_solid_classes,
    make_static,
    make_non_static,
)
from inference.controller_search_structures import ActionSet
from inference.object_properties_inference.change_theory import (
    add_shooting_action_to_agent_action_set,
)
from inference.controller_cache import Cache
from tests.profiling.profile import log


def print_controller_details(option, rank="best"):
    if option[rank] is None:
        logging.info("class: {}, controller: {}".format(option["class_name"], None))
        return

    desc = option[rank]

    logging.info(
        "class: {}, controller: {}, actionset: {} params: {} error: {}\nmappings: {}\n".format(
            option["class_name"],
            desc["name"],
            desc["action_set_name"],
            desc["params"],
            desc["error"],
            desc["mappings"],
        )
    )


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


def set_action_set(theory, name, value):
    for action_set in theory.game_desc["descriptions"]["action_sets"]:
        if action_set["name"] == name:
            action_set["mappings"] = value["mappings"]
            return

    theory.game_desc["descriptions"]["action_sets"].append(value)


def set_controller(theory, class_name, controller_description):
    """Mutate base theory and set controller w/ action set."""
    if controller_description is None:
        return

    # Now we have the controller and the actionset
    mutate_controller(
        theory,
        class_name,
        controller_description["name"],
        controller_description["params"],
    )

    # create ActionSet
    action_set = ActionSet(controller_description["mappings"])
    name = str(hashlib.sha1(str(class_name)).hexdigest())
    node = dfs(theory, class_name)
    node["props"]["actionset"] = {"name": name, "params": []}

    # update base theory
    for action_set_attempt in action_set.serialize(name, node):
        set_action_set(theory, name, action_set_attempt)


def init_prop(theory, param, class_name):
    space = theory.scene._lexicon.properties[param].space
    left = space._l
    right = space._r
    val = (left + right) / 2

    # # NOTE(JP): setting mass to 1 across games.
    # val = 1.0

    theory_object = [
        c
        for c in theory.game_desc["descriptions"]["classes"]
        if c["name"] == class_name
    ][0]
    theory_object["props"]["mass"] = val
    return val


def update_masks_in_theory(solid_classes, theory):
    """Update masks for objects that are solid."""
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
                    # logging.debug("Collision: {}".format(c))
                    for obj_id in c.objects:
                        if obj_id in state["instances"].keys():
                            del state["instances"][obj_id]


def remove_agent_in_frozen_states(sah, object_classes, **kwargs):
    """Remove the agent object in the state action history."""
    agent_class = (
        object_classes["agent_class"] if "agent_class" in object_classes else None
    )

    if agent_class is None:
        return

    for state, _ in sah:
        if state["agent_frozen"]:
            for obj_id, obj in state["instances"].iteritems():
                if obj["name"] == agent_class:
                    logging.info("Deleted agent object from working SAH.")
                    del state["instances"][obj_id]


def count_objects_in_sah(state_action_history, class_name):
    count = 0
    for state, _ in state_action_history:
        for _, obj in state["instances"].iteritems():
            if str(obj["name"]) == class_name:
                count += 1
    return count


def filter_classes_with_low_observations(
    state_action_history, candidate_classes, required_count_per_class=25
):
    """Filter class with a low number of observations in the state action history.

    TODO(JP): The default value of required_ratio is not tuned.
    TODO(Sergio): Move required_ratio to hyperparameters
    """
    filtered_classes = []

    for class_name in candidate_classes:
        object_count = count_objects_in_sah(state_action_history, class_name)
        if object_count >= required_count_per_class:
            filtered_classes.append(class_name)
        else:
            logging.info(
                "Not enough observations for class {}: {} obs".format(
                    class_name, object_count
                )
            )

    return filtered_classes


def filter_classes_with_low_new_evidence(
    state_action_history,
    controller_cache,
    candidate_classes,
    min_new_effective_evidence,
):
    """
    Given a list of candidate classes, return a list of classes that have more than a
    minimum number of new effective evidence
    """
    filtered_candidate_classes = []
    for class_name in candidate_classes:
        last_evaluated_timestep = (
            controller_cache.get_last_evaluated_timestep_from_class(class_name)
        )

        logging.info('Last evaluated timestep for class {}: {}'.format(class_name, last_evaluated_timestep))

        new_effective_evidence = count_objects_in_sah(
            state_action_history[last_evaluated_timestep:], class_name
        )
        if (
            new_effective_evidence > min_new_effective_evidence
            or last_evaluated_timestep == 0
        ):
            filtered_candidate_classes.append(class_name)
    return filtered_candidate_classes


class PropertyDetector(object):
    def __init__(
        self,
        sah_object,
        class_descriptions={},
        detected_conditions=[],
        recalculate_steps=20,
        effective_evidence_window=500,
        min_new_effective_evidence=50,
        class_ids=[],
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
        -----
        """

        self.state_action_history = sah_object
        self.sah = [element for element in sah_object.get_interpolated_sah()]
        self.class_descriptions = class_descriptions
        self.detected_conditions = detected_conditions
        self.recalculate_steps = recalculate_steps
        self.effective_evidence_window = effective_evidence_window
        self.min_new_effective_evidence = min_new_effective_evidence
        self.class_ids = class_ids
        self.object_classes = object_classes
        self.metacontroller = metacontroller

        if best_theory is None:
            self.best_theory, _ = load_theory_blank(
                self.sah,
                solid_classes=get_solid_classes(
                    self.detected_conditions,
                    self.state_action_history.get_non_perceived_solid_classes(),
                    self.state_action_history.get_non_perceived_non_solid_classes(),
                ),
            )
        else:
            self.best_theory = best_theory

        self.working_theory = None
        self.steps_since_last_compute = 0
        self.best_keyboard_controller_ever = {}
        self.classes_to_candidate_controllers = {}
        self.classes_that_move = set()
        self.class_movement = {}
        self.working_class_movement = {}
        self.collision_dict = {}
        self.solid_classes = []
        self.non_solid_classes = []
        self.classes_to_controller_errors = {}
        self.optimized_classes = []
        self.best_class_controller = {}  # last 2 controller_descs chosen for each class
        self.jump_start_bullet_to_walker = False
        self.controller_cache = Cache()

    def get_solid_classes(self):
        return self.solid_classes

    def get_steps_since_last_compute(self):
        return self.steps_since_last_compute

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes
        self.set_shooting_action_to_agent()
        self.set_walker_controller_to_bullet_class()

    def set_class_descriptions(self, class_descriptions):
        self.class_descriptions = class_descriptions

    def run_object_properties_inference(self, state, action, object_classes):
        """Add new step to the property detector."""
        self.steps_since_last_compute += 1
        self.object_classes = object_classes
        self.sah.append((state, action))

        if self.steps_since_last_compute >= self.recalculate_steps:
            log("updating model...")
            self.run_inference()
            self.steps_since_last_compute = 0

        return self.best_theory

    def reset_internals(self):
        self.classes_to_candidate_controllers = {}
        self.optimized_classes = []

    def run_inference(self):
        """Update best_theory with class properties inferred from empirical evidence (SAH).

        For each class we will infer the following properties.
            1. Controller w/ ActionSet and parameters.
            3. Physics properties.

        """

        self.reset_internals()

        # Build the working state action history and theory
        working_sah = self.build_working_sah()
        working_theory = self.best_theory.copy()
        classes_in_theory = get_leaf_class_names(working_theory)

        # Update Physical properties of the working theory.
        working_theory = self.update_physical_properties(working_theory, working_sah)

        # Get candidate classes
        candidate_classes = self.get_candidate_classes(classes_in_theory, working_sah)

        # Joint search
        self.compute_collisions_per_class()
        self.joint_mass_and_controller_search(
            candidate_classes, working_theory, working_sah
        )
        self.normalize_controller_candidate_errors()
        self.update_classes_to_controller_errors()
        self.keyboard_options = self.optimize_best_controllers(
            working_sah, working_theory
        )

        # Enforce single keyboard controller per class
        self.keyboard_enforcement(working_theory, candidate_classes, candidate_classes)

        # Reset theory
        reset_theory(working_theory, working_sah)

        # Update theory
        self.update_best_theory(working_theory)

    def build_working_sah(self):
        working_sah = deepcopy(self.sah)
        remove_colliding_objects(working_sah, self.detected_conditions)
        remove_agent_in_frozen_states(working_sah, self.object_classes)
        return working_sah

    def update_physical_properties(self, working_theory, working_sah):
        def update_solidity_properties(classes_in_theory, working_theory):
            # Get the classes that participate in physics collisions. (solid classes)
            self.solid_classes = get_solid_classes(
                self.detected_conditions,
                self.state_action_history.get_non_perceived_solid_classes(),
                self.state_action_history.get_non_perceived_non_solid_classes(),
            )
            self.non_solid_classes = [
                i for i in classes_in_theory if i not in self.solid_classes
            ]

            # Update masks for objects that are solid.
            update_masks_in_theory(self.solid_classes, working_theory)

        def update_motion_properties(classes_in_theory, working_theory, working_sah):
            # Get dynamic properties.
            self.classes_that_move = get_moving_classes_from_sah(
                working_sah,
                classes_in_theory,
                self.class_movement,
                self.state_action_history.get_non_perceived_classes(),
            )
            self.metacontroller.planner_consistency.classes_that_move = (
                self.classes_that_move
            )

            # Update dynamic objects
            for clazz in self.classes_that_move:
                make_non_static(working_theory, clazz)

            # Update static objects
            for clazz in classes_in_theory:
                if (
                    clazz not in self.classes_that_move
                    and not self.class_movement[clazz]["did_class_move"]
                ):
                    make_static(working_theory, clazz)

        # Get classes in the theory
        classes_in_theory = get_leaf_class_names(working_theory)

        # Update solidity properties
        update_solidity_properties(classes_in_theory, working_theory)

        # Update motion properties
        update_motion_properties(classes_in_theory, working_theory, working_sah)

        return working_theory

    def get_candidate_classes(self, classes_in_theory, working_sah):
        # 1. Get all classes from theory
        candidate_classes = classes_in_theory

        # 2. Candidate classes that have a high positional error
        candidate_classes = self.get_classes_with_high_positional_error(
            classes_in_theory
        )

        # 2. Candidate classes move
        candidate_classes = [
            i for i in candidate_classes if i in self.classes_that_move
        ]

        # 3. Candidate classes have a minimum number of observations
        # to avoid perception crap.
        candidate_classes = filter_classes_with_low_observations(
            working_sah, candidate_classes
        )

        # 4. Candidate classes should have enough new effective
        # evidence
        candidate_classes = filter_classes_with_low_new_evidence(
            working_sah,
            self.controller_cache,
            candidate_classes,
            self.min_new_effective_evidence
        )
        return candidate_classes

    def compute_collisions_per_class(self):
        """
        Compute the number of collisions for each class

        :param solid_classes: a list of strings, each of which is the name of a solid class
        """

        EOS_classes = ["-1", "-2", "-3", "-4"]
        self.collision_dict = dict([(c, []) for c in self.solid_classes])

        # populate collision dict
        for t in range(len(self.detected_conditions)):
            for dc in self.detected_conditions[t]:
                if dc.name != "PhysicsCollision":
                    continue
                class_1 = str(dc.params[0].class_name)
                class_2 = str(dc.params[1].class_name)
                if class_1 in EOS_classes or class_2 in EOS_classes:
                    continue
                self.collision_dict[class_1].append(class_2)
                self.collision_dict[class_2].append(class_1)

    def joint_mass_and_controller_search(
        self, candidate_classes, working_theory, working_sah
    ):
        non_solid_classes = deepcopy(self.non_solid_classes)
        self.votes = dict([(c, 0) for c in self.solid_classes])

        # Keep track of top two parametrizations for each class
        for class_name in candidate_classes:
            if class_name not in self.best_class_controller:
                self.best_class_controller[class_name] = deque(maxlen=2)

        # RUN JOINT SEARCH
        candidate_class = self.decide_which_class_to_run_first(
            candidate_classes, non_solid_classes
        )
        logging.info("Candidate classes")
        logging.info(candidate_classes)
        while candidate_class is not None:
            logging.debug("%" * 50)
            logging.debug("JOINT SEARCH ON: {}".format(candidate_class))
            logging.debug("%" * 50)

            if candidate_class in candidate_classes:
                if self.optimized_classes == []:
                    mass = init_prop(working_theory, "mass", candidate_class)
                    logging.info("MASS OF {}: {}".format(candidate_class, mass))
                else:
                    mass = run_mass_calculation(
                        self.sah,
                        candidate_class,
                        self.optimized_classes,
                        self.detected_conditions,
                        working_theory,
                    )

                from inference import experience_replay

                experience_replay.HAS_ER_BEEN_RUN = False

                # Run controller search
                self.run_controller_search_for_class(
                    candidate_class, candidate_classes, working_theory, working_sah
                )

            else:
                # Looks like this is no longer a problem because
                # everytime we increase the n_selection will be because we are doing well
                # with our current parametrization.

                # TODO(JP): The only case I'm still thinking about is when there isn't new
                # evidence in our working SAH and we increase n_selection just because another
                # 100 steps went by and there was no evidence. How much more evidence makes
                # it worthwhile to rerun the procedure for a class?
                if (
                    candidate_class in self.best_class_controller
                    and len(self.best_class_controller[candidate_class]) != 0
                    and "n_selections"
                    in self.best_class_controller[candidate_class][-1]
                ):
                    self.best_class_controller[candidate_class][-1]["n_selections"] += 1

            self.optimized_classes.append(candidate_class)
            if candidate_class in self.solid_classes:
                self.update_votes(candidate_class)
            candidate_class = self.decide_which_class_to_run_next(non_solid_classes)

    def decide_which_class_to_run_first(self, candidate_classes, non_solid_classes):
        """
        If there are any solid classes, then the most colliding class is the one that should be
        run first. Otherwise, the first candidate class is the one that should be run first
        """

        candidate_class = None
        if self.solid_classes:
            candidate_class = self.most_colliding_class(self.solid_classes)
        elif candidate_classes:
            candidate_class = candidate_classes[0]
            non_solid_classes.pop(0)

        return candidate_class

    def decide_which_class_to_run_next(self, non_solid_classes):
        """
        If there are any solid classes, then the function will return the class with the highest
        vote. Otherwise, it will return the first non-solid class in the list

        """
        if self.solid_classes and sum(self.votes.values()) != 0:
            candidate_class = max(self.solid_classes, key=lambda c: self.votes[c])
        else:
            # optimize non-solid classes if all votes are 0
            if set(self.optimized_classes).issubset(set(self.solid_classes)) and len(
                self.solid_classes
            ) > len(self.optimized_classes):
                candidate_class = list(
                    set(self.solid_classes) - set(self.optimized_classes)
                )[0]
            elif len(non_solid_classes) > 0:
                candidate_class = non_solid_classes.pop(0)
            else:
                candidate_class = None

        return candidate_class

    def run_controller_search_for_class(
        self, candidate_class, candidate_classes, working_theory, working_sah
    ):
        def get_effective_evidence(sah, candidate_class):

            last_evaluated_timestep = (
                self.controller_cache.get_last_evaluated_timestep_from_class(candidate_class)
            )
            steps_necessary, times_observed = 0, 0
            for state, _ in sah[::-1]:
                for _, obj in state["instances"].iteritems():
                    if str(obj["name"]) == candidate_class:
                        times_observed += 1

                steps_necessary += 1
                current_timestep = len(sah) - steps_necessary

                # We require enough effective evidence
                if times_observed >= self.effective_evidence_window:

                    # But we also want to use all the available and
                    # non-evaluated evidence
                    if current_timestep < last_evaluated_timestep:
                        break

            logging.info('Using last {} for class {}'.format(max(0, len(sah) - steps_necessary), candidate_class))
            return sah[max(0, len(sah) - steps_necessary) :], times_observed

        class_to_custom_lib = {v[0]: k for k, v in self.object_classes.iteritems()}
        class_custom_controller_lib = (
            class_to_custom_lib[candidate_class]
            if candidate_class in class_to_custom_lib
            else None
        )

        # TODO(S)
        # Filter for the last n observations of the candidate_class
        filtered_state_action_history, times_observed = get_effective_evidence(
            working_sah, candidate_class
        )

        logging.info(
            "State action history size {} for {} observations".format(
                len(filtered_state_action_history), times_observed
            )
        )

        # Intantiate controller search for candidate_class
        controller_search = ControllerSearch(
            working_theory,
            filtered_state_action_history,
            self.class_descriptions,
            object_classes=self.object_classes,
            effective_evidence_observations=self.effective_evidence_window
        )

        # TODO(S) We dont have to return the second_best_controller_desc
        # Run controller search for candidate class
        (
            best_controller_desc,
            second_best_controller_desc,
            class_to_candidate_controllers,
        ) = controller_search.run_controller_search(
            candidate_class,
            detected_conditions=self.detected_conditions,
            class_percentage_moved=self.class_movement[candidate_class][
                "class_percentage_moved"
            ],
            custom_controller_lib=class_custom_controller_lib,
            cache=self.controller_cache,
        )

        ########################
        # NOTE(JP): TEST CACHE #
        ########################
        # logging.info(self.controller_cache)
        # for c in self.controller_cache.class_to_cache.values():
        #     logging.info(c)
        #     for h in c.controllers_to_cache.values():
        #         logging.info(h)

        if best_controller_desc is None:
            # NOTE(S): doesn't make sense to remove here and not in the else
            candidate_classes.remove(candidate_class)

            if (
                candidate_class in self.best_class_controller
                and len(self.best_class_controller[candidate_class]) != 0
                and "n_selections" in self.best_class_controller[candidate_class][-1]
            ):
                self.best_class_controller[candidate_class][-1]["n_selections"] += 1
        else:
            self.best_class_controller[candidate_class].append(best_controller_desc)
            self.classes_to_candidate_controllers.update(class_to_candidate_controllers)

        logging.info("best_class_controller", self.best_class_controller)
        logging.info(
            "class_to_candidate_controllers returned", class_to_candidate_controllers
        )
        logging.info(
            "classes_to_candidate_controllers", self.classes_to_candidate_controllers
        )

    def normalize_controller_candidate_errors(
        self,
    ):
        errors = []
        for (
            _,
            class_candidate_controllers,
        ) in self.classes_to_candidate_controllers.iteritems():
            for candidate_controller in class_candidate_controllers:
                errors.append(candidate_controller["error"])

        mean, std = np.mean(errors), np.std(errors)
        for (
            _,
            class_candidate_controllers,
        ) in self.classes_to_candidate_controllers.iteritems():
            for candidate_controller in class_candidate_controllers:
                candidate_controller["normalized_error"] = (
                    candidate_controller["error"] - mean
                ) / std

    def update_classes_to_controller_errors(self):
        for (
            class_id,
            candidate_controllers,
        ) in self.classes_to_candidate_controllers.items():
            if class_id not in self.classes_to_controller_errors.keys():
                self.classes_to_controller_errors[class_id] = {}

            candidate_controllers = self.copy_constraint_controller_space_for_class(
                class_id
            )
            # find the best controller in current CS run
            best_current_controller_id = min(
                candidate_controllers, key=lambda controller: controller["error"]
            )["id"]

            for controller in candidate_controllers:
                if (
                    controller["id"]
                    not in self.classes_to_controller_errors[class_id].keys()
                ):
                    # TODO(JP): we should be initializing the keys: n_selections.
                    # We can't because there is an if statement that uses the fact that
                    # the field is not in the dict (messy).
                    self.classes_to_controller_errors[class_id][controller["id"]] = {
                        "composite_score": 0.0
                    }

                self.classes_to_controller_errors[class_id][controller["id"]][
                    "controller_description"
                ] = controller

                if (
                    "errors"
                    not in self.classes_to_controller_errors[class_id][
                        controller["id"]
                    ].keys()
                ):
                    self.classes_to_controller_errors[class_id][controller["id"]][
                        "errors"
                    ] = []
                    self.classes_to_controller_errors[class_id][controller["id"]][
                        "normalized_errors"
                    ] = []

                self.classes_to_controller_errors[class_id][controller["id"]][
                    "errors"
                ].append(controller["error"])
                self.classes_to_controller_errors[class_id][controller["id"]][
                    "normalized_errors"
                ].append(controller["normalized_error"])

                # if n_selections is not a key => this controller has never been a candidate.
                # else it has been and n_selections denotes how many times its had the lowest experience replay error
                if (
                    "n_selections"
                    not in self.classes_to_controller_errors[class_id][controller["id"]]
                ):
                    self.classes_to_controller_errors[class_id][controller["id"]][
                        "n_selections"
                    ] = 0
                if controller["id"] == best_current_controller_id:
                    self.classes_to_controller_errors[class_id][controller["id"]][
                        "n_selections"
                    ] += 1

            # Rank controllers
            # -----

            total_number_of_cs_runs = 0
            for _, cont in self.classes_to_controller_errors[class_id].iteritems():
                if "n_selections" in cont.keys():
                    total_number_of_cs_runs += cont["n_selections"]

            for _, controller in self.classes_to_controller_errors[
                class_id
            ].iteritems():
                if "n_selections" in controller.keys():
                    controller["composite_score"] = self.calculate_controller_score(
                        controller, total_number_of_cs_runs
                    )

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
                if v["name"] == controller_type:
                    candidates.append(v)
            return candidates

        # Maps classes to concept
        class_to_custom_lib = {v[0]: k for k, v in self.object_classes.iteritems()}

        concept = None
        if class_name in class_to_custom_lib.keys():
            concept = class_to_custom_lib[class_name]

        # NOTE(JP): If the class we are looking at is either a bullet or an agent
        # then contraint the controller space to the concept's controller type.
        class_unfiltered_candidates = self.classes_to_candidate_controllers[class_name]
        if (
            concept == "bullet_class"
        ):  # class_name == "600": # or #get rid of this later
            logging.info(
                "Constraining controller space for class {} to {}".format(
                    class_name, concept
                )
            )
            logging.info(
                "Unfiltered candidates: {} candidates".format(
                    len(class_unfiltered_candidates)
                )
            )
            class_controller_candidates = get_candidate_controllers_for_class(
                class_unfiltered_candidates, "Walker"
            )
            logging.info(
                "Filtered candidates: {} candidates".format(
                    len(class_controller_candidates)
                )
            )
        # elif concept == "agent_class":
        #     class_controller_candidates = get_candidate_controllers_for_class(
        #         class_unfiltered_candidates,
        #         "Keyboard"
        #     )
        else:
            class_controller_candidates = class_unfiltered_candidates

        return class_controller_candidates

    def update_votes(self, clazz):
        for c in self.votes.keys():
            if c in self.optimized_classes:
                self.votes[c] = 0
                continue
            self.votes[c] += self.collision_dict[clazz].count(c)

    def optimize_best_controllers(self, sah, theory):
        """Assign candidate controller with min normalized error each class."""
        # If classes of interest is populated it means we are rerunning CS for specific classes

        keyboard_options = []
        for (
            class_name,
            class_candidate_controllers,
        ) in self.classes_to_candidate_controllers.iteritems():
            best_controller_description = self.get_best_controller_for_class(class_name)
            self.update_class_controller(class_name, best_controller_description)

            if "Keyboard" in str(best_controller_description["name"]):
                logging.debug(
                    "BEST CONTROLLER FOR CLASS {} IS KEYBOARD".format(class_name)
                )
                second_controller_description = (
                    self.get_best_nonkeyboard_controller_for_class(class_name)
                )
                keyboard_options.append(
                    {
                        "class_name": class_name,
                        "best": best_controller_description,
                        "second": second_controller_description,
                    }
                )

            set_controller(theory, class_name, best_controller_description)

        return keyboard_options

    def update_class_controller(self, class_name, controller_desc):
        self.best_class_controller[class_name][-1] = controller_desc

    def get_best_controller_for_class(self, class_name):
        """Get controller with min mean error."""
        class_controller_candidates = self.constraint_controller_space_for_class(
            class_name
        )

        best_controller = max(
            class_controller_candidates.values(),
            key=lambda controller: controller["composite_score"],
        )

        controller_description = best_controller["controller_description"]
        controller_description["n_selections"] = best_controller["n_selections"]
        controller_description["composite_score"] = best_controller["composite_score"]

        logging.info("$" * 50)
        logging.info("Class name: {}".format(class_name))
        logging.info("Controller selected is the one with the min mean error.")
        logging.info("Available controllers: ")
        logging.info(
            {
                k: (
                    ("composite_score", c["composite_score"]),
                    ("normalized_errors", np.mean(c["normalized_errors"])),
                    ("errors", np.mean(c["errors"])),
                    ("n_selections", c["n_selections"]),
                )
                for k, c in class_controller_candidates.iteritems()
            }
        )

        # choose this controller if we have enough evidence
        if best_controller["n_selections"] >= 2:
            logging.info(
                "Controller selected: (lowest error + enough evidence of {})".format(
                    best_controller["n_selections"]
                )
            )
            logging.info(controller_description)
            logging.info("$" * 50)
            return controller_description

        # else, find controllers with enough evidence
        evidence_controllers = [
            c for c in class_controller_candidates.values() if c["n_selections"] >= 2
        ]

        # if no class has enough evidence, don't switch unless first CS in which case pick lowest error
        if evidence_controllers == []:
            assert len(self.best_class_controller[class_name]) > 0

            if len(self.best_class_controller[class_name]) == 1:
                logging.info(
                    "Controller selected: (lowest error + not enough evidence for any controller)"
                )
                logging.info(controller_description)
                logging.info("$" * 50)
                return controller_description
            else:
                controller_description = self.best_class_controller[class_name][0]
                logging.info(
                    "Controller selected: (previous controller + not enough evidence for any controller)"
                )
                logging.info(controller_description)
                logging.info("$" * 50)
                return controller_description

        # else, pick best controller with enough evidence
        # best_evidence_controller = min(
        #     evidence_controllers,
        #     key = lambda controller: np.mean(controller["normalized_errors"])
        # )

        # else, pick best controller with the highest bayesian score
        # TODO(JP): EXPLAIN if this works
        best_evidence_controller = max(
            evidence_controllers, key=lambda controller: controller["composite_score"]
        )

        controller_description = best_evidence_controller["controller_description"]
        controller_description["n_selections"] = best_evidence_controller[
            "n_selections"
        ]
        logging.info("Controller selected: (best controller with enough evidence)")
        logging.info(controller_description)
        logging.info("$" * 50)
        return controller_description

    def get_best_nonkeyboard_controller_for_class(self, class_name):
        """Get non-keyboard controller with second min mean error."""
        candidate_controllers = [
            c
            for c in self.classes_to_controller_errors[class_name].values()
            if "Keyboard" not in str(c["controller_description"]["name"])
        ]
        best_controller = max(
            candidate_controllers,
            key=lambda controller: np.mean(controller["composite_score"]),
        )
        best_controller_description = best_controller["controller_description"]

        return best_controller_description

    def keyboard_enforcement(self, theory, candidate_classes, classes_of_interest):
        keyboard_options = self.keyboard_options
        logging.info("DEBUG LOG FOR KEYBOARD ENFORCEMENT\n")
        logging.info(
            "KEYBOARD OPTIONS: {}\n\nBEST KEYBOARD CONTROLLER EVER: {}\n\n".format(
                keyboard_options, self.best_keyboard_controller_ever
            )
        )

        if len(keyboard_options) + int(self.best_keyboard_controller_ever != {}) > 1:
            logging.info("ENFORCING SINGLE KEYBOARD")
            self.best_keyboard_controller_ever = (
                self.enforce_single_keyboard_controller(
                    theory,
                    keyboard_options,
                    candidate_classes,
                    self.best_keyboard_controller_ever,
                    self.class_descriptions,
                )
            )

        elif len(keyboard_options) == 1 and self.best_keyboard_controller_ever == {}:
            # if there's just one keyboard, it should be the best
            self.best_keyboard_controller_ever = keyboard_options[0]

        elif (
            len(keyboard_options) == 0
            and self.best_keyboard_controller_ever != {}
            and classes_of_interest == []
        ):
            if self.best_keyboard_controller_ever["class_name"] in candidate_classes:
                # CS was run on old best keyboard class but non-keyboard controller assigned
                self.best_keyboard_controller_ever = {}
            else:
                self.best_keyboard_controller_ever["best"]["n_selections"] += 1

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
                if v["controller_description"]["name"] == controller_type:
                    candidates[k] = v
            return candidates

        # Maps classes to concept
        class_to_custom_lib = {v[0]: k for k, v in self.object_classes.iteritems()}

        concept = None
        if class_name in class_to_custom_lib.keys():
            concept = class_to_custom_lib[class_name]

        # NOTE(JP): If the class we are looking at is either a bullet or an agent
        # then contraint the controller space to the concept's controller type.
        class_unfiltered_candidates = self.classes_to_controller_errors[class_name]
        if (
            concept == "bullet_class"
        ):  # class_name == "600": # or #get rid of this later
            logging.info(
                "Constraining controller space for class {} to {}".format(
                    class_name, concept
                )
            )
            logging.info(
                "Unfiltered candidates: {} candidates".format(
                    len(class_unfiltered_candidates)
                )
            )
            class_controller_candidates = get_candidate_controllers_for_class(
                class_unfiltered_candidates, "Walker"
            )
            logging.info(
                "Filtered candidates: {} candidates".format(
                    len(class_controller_candidates)
                )
            )
        # elif concept == "agent_class":
        #     class_controller_candidates = get_candidate_controllers_for_class(
        #         class_unfiltered_candidates,
        #         "Keyboard"
        #     )
        else:
            class_controller_candidates = class_unfiltered_candidates

        return class_controller_candidates

    def calculate_controller_score(self, controller, total_number_of_cs_runs):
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
            mean_score_prior = 0.90
            return mean_score_prior ** (controller_mean_error)

        likelihood = calculate_likelihood(
            controller["n_selections"], total_number_of_cs_runs
        )
        prior = calculate_controller_prior(np.mean(controller["errors"]))
        return prior * likelihood

    def enforce_single_keyboard_controller(
        self,
        theory,
        keyboard_options,
        candidate_classes,
        best_keyboard_controller_ever,
        class_descriptions,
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
            if best_keyboard_controller_ever["class_name"] not in candidate_classes:
                logging.info("$" * 35)
                logging.info("old best_keyboard_controller_ever:")
                print_controller_details(best_keyboard_controller_ever, "best")
                logging.info("$" * 35)
                best_keyboard_controller_ever["best"]["n_selections"] += 1
                keyboard_options.append(best_keyboard_controller_ever)

        # NOTE(JP): Add prior that favors controllers who have appeared in most frames.
        # The prior is incorporated by dividing the error by the percentage of the class
        # appearance in the game.

        classes_with_enough_presence = []
        for controller in keyboard_options:
            aux = class_descriptions[controller["class_name"]][
                "perc_class_presence_in_game"
            ]
            if aux > 0.5:
                classes_with_enough_presence.append(controller)
            # modifier = 1.0 / aux if aux > 0 else 1e6
            # controller['best']['mod_error'] = np.mean(controller['best']['normalized_error']) * modifier

        keyboard_options = classes_with_enough_presence

        # while finding best keyboard, place highest priority on evidence i.e. a low evidence
        # controller cannot beat a high evidence one even if its error is lower
        # if both have low evidence, then don't switch; only increment n_selections of best_ever
        evidence_keyboard_options = []
        for c in keyboard_options:
            if c["best"]["n_selections"] >= 2:
                evidence_keyboard_options.append(c)

        if evidence_keyboard_options != []:
            best_keyboard_controller = max(
                evidence_keyboard_options, key=lambda x: x["best"]["composite_score"]
            )

            logging.info("-" * 35)
            logging.info("BEST KEYBOARD: (BEST CONTROLLER WITH ENOUGH EVIDENCE)")
            print_controller_details(best_keyboard_controller, "best")
            logging.info("-" * 35)
        else:
            if (
                best_keyboard_controller_ever != {}
                and best_keyboard_controller_ever["class_name"] not in candidate_classes
            ):
                # stick to same class
                best_keyboard_controller = best_keyboard_controller_ever
                logging.info("-" * 35)
                logging.info(
                    "BEST KEYBOARD: (NO EVIDENCE FOR ANY CLASS + STICK TO OLD BEST KEYBOARD)"
                )
                print_controller_details(best_keyboard_controller, "best")
                logging.info("-" * 35)
            else:
                best_keyboard_controller = max(
                    keyboard_options, key=lambda x: x["best"]["composite_score"]
                )
                logging.info("-" * 35)
                logging.info(
                    "BEST KEYBOARD: (NO EVIDENCE FOR ANY CLASS + PICK KEYBOARD WITH LOWEST ERROR)"
                )
                print_controller_details(best_keyboard_controller, "best")
                logging.info("-" * 35)

        # set second best controllers for all other classes
        for bc in keyboard_options:
            if bc["class_name"] != best_keyboard_controller["class_name"]:
                logging.info("Controller not selected as KEYBOARD:")

                # update best class controller
                if bc["class_name"] not in candidate_classes:
                    self.best_class_controller[bc["class_name"]].append(bc["second"])
                else:
                    self.update_class_controller(bc["class_name"], bc["second"])

                set_controller(theory, bc["class_name"], bc["second"])
                print_controller_details(bc, "second")

        return best_keyboard_controller

    def get_classes_with_high_positional_error(self, classes_in_theory):
        """Candidate classes for controller search are classes that
        show a high delta (position error) for the current controller.

        A delta is considered "high" if is's greater than the hyperparamenter
        CONSISTENCY_THRESHOLD
        """

        return self.metacontroller.get_classes_for_controller_search(classes_in_theory)

    def most_colliding_class(self, solid_classes):
        """pick first class to optimize"""
        return max(solid_classes, key=lambda c: len(self.collision_dict[c]))

    def update_best_theory(self, working_theory):
        if self.best_theory is None:
            self.best_theory = working_theory

        old_game_desc = self.best_theory.game_desc
        new_game_desc = working_theory.game_desc

        join_classes(old_game_desc, new_game_desc)
        join_action_sets(old_game_desc, new_game_desc)
        self.best_theory.game_desc = old_game_desc
        self.best_theory._scene = None  # Required to re-initialization of scene.

    def set_walker_controller_to_bullet_class(self):
        """Jump start the bullet concept with a walker."""
        logging.info('Setting walker controller to bullet class')

        bullet_class = None
        if "bullet_class" in self.object_classes:
            bullet_class, _, _ = self.object_classes["bullet_class"]

        if self.jump_start_bullet_to_walker:
            logging.info('jump_start_bullet_to_walker')

        if bullet_class is None:
            logging.info('Bullet class not in object classes')
            return

        # We haven't run CS for bullets yet
        if bullet_class not in self.classes_to_controller_errors:
            logging.info('bullet_class not in self.classes_to_controller_error')
            logging.info(self.classes_to_controller_errors)
            return

        working_theory = self.best_theory.copy()

        # Find best walker for bullet
        best_walker_parametrization = self.get_best_controller_for_class(bullet_class)
        self.update_class_controller(bullet_class, best_walker_parametrization)

        # I think this function updates the theory
        logging.info("Setting Walker controller to bullet {}".format(bullet_class))
        logging.info(best_walker_parametrization)
        set_controller(working_theory, bullet_class, best_walker_parametrization)

        # Do I have to reset the theory or something?
        self.update_best_theory(working_theory)
        # self.jump_start_bullet_to_walker = True

    def set_shooting_action_to_agent(self):
        working_theory = self.best_theory.copy()
        working_theory = add_shooting_action_to_agent_action_set(
            working_theory, self.object_classes
        )
        self.update_best_theory(working_theory)
