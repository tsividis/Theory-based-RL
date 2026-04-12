"""
consistency.py
-----
This class is defined in order to store the delta between actual and imagined state.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict, Counter
from scipy.spatial import distance
import numpy as np

# Third Party
from absl import app
from absl import flags
from absl import logging
from IPython import embed
from pprint import pprint

# Local
from game_description_analysis import (
    player_emit_params,
    get_moving_classes,
    dangerous_classes,
    unpredictable_classes,
    player_classes,
    get_all_classes
)
from hyperparameters import CONSISTENCY_PARAMS

#####################
#                   #
#    Consistency    #
#                   #
#####################


class Consistency(object):
    """An Object that stores the position delta for objects in an imagined and an observed state.

    Attributes:
        current_timestep: last timestep in which values were observed
        delta_classes_to_timesteps: Error delta stored for each class by timestep
        delta_timesteps_to_classes: Error delta stored for each timestep by class
        delta_classes_to_controllers: TODO
        classes_to_final_deltas: TODO
    """

    def __init__(self, METACONTROLLER_PARAMS, CONSISTENCY_PARAMS, type, metacontroller):
        self.metacontroller = metacontroller
        self.type = type
        self.current_timestep = 0
        self.CONSISTENCY_PARAMS = CONSISTENCY_PARAMS
        self.state_monitor = {}
        self.state_monitor["consistent"] = True
        self.delta_classes_to_timesteps = defaultdict(lambda: defaultdict(lambda: {}))
        self.delta_timesteps_to_classes = defaultdict(lambda: defaultdict(lambda: {}))
        self.delta_classes_to_controllers = defaultdict(lambda: defaultdict(lambda: {}))
        self.CONSISTENCY_THRESHOLD = CONSISTENCY_PARAMS["CONSISTENCY_THRESHOLD"]
        self.classes_to_final_deltas = defaultdict(list)
        self.classes_that_move = set()
        self.controller_searches_for_classes = {}
        self.controller_change_improvements = {}
        self.classes_controllers = {}
        self.classes_to_controllers_final_deltas = {}
        self.EVENT_THRESHOLDS = CONSISTENCY_PARAMS["EVENT_THRESHOLDS"]
        self.DISTANCE_THRESHOLD = CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"]
        self.missing_events = {}
        self.pairs_discarded = set()
        self.pairs_to_discard = set()
        self.num_unreached_subgoals = 0

    # Public
    # -----

    def is_plan_consistent(self):
        logging.info(self.type)
        assert self.type == "planner", "Only applies to planner_consistency."

        if not self.state_monitor["consistent"]:
            return False
        else:
            return True

    def get_deltas_for_class(self, class_id):
        return self.delta_classes_to_timesteps[class_id]

    def get_deltas_for_timestep(self, timestep):
        return self.delta_timesteps_to_classes[timestep]

    def get_classes_for_controller_search(self, candidate_classes):
        """Get filtered classes for controller search.
        """
        classes_subset = []
        for candidate_class in candidate_classes:
            if candidate_class in self.classes_to_final_deltas.keys():
                if self.classes_to_final_deltas[candidate_class][-1] > self.CONSISTENCY_THRESHOLD:
                    classes_subset.append(candidate_class)
                    logging.debug(
                        "NOT FILTER: Class {} with delta {} > {}".format(
                            candidate_class,
                            self.classes_to_final_deltas[candidate_class][-1],
                            self.CONSISTENCY_THRESHOLD,
                        )
                    )
                else:
                    logging.debug(
                        "Class {} filtered with delta {} <= {}".format(
                            candidate_class,
                            self.classes_to_final_deltas[candidate_class][-1],
                            self.CONSISTENCY_THRESHOLD,
                        )
                    )
            else:
                classes_subset.append(candidate_class)

        for c in classes_subset:
            if c in self.controller_searches_for_classes.keys():
                self.controller_searches_for_classes[c] += 1
            else:
                self.controller_searches_for_classes[c] = 1

        controller_improvement_log(
            candidate_classes,
            self.classes_controllers,
            self.classes_to_controllers_final_deltas,
            self.controller_searches_for_classes,
        )

        return classes_subset

    def planner_update(
        self, observable_states, imagined_states, game_desc, is_agent_frozen
    ):
        if len(imagined_states) <= 2:
            return

        self.generate_class_categories_from_description(game_desc)

        observable_state = observable_states[-1]
        imagined_state = imagined_states[len(imagined_states)-2]
        current_timestep = observable_state['timestep']

        # Log to see frozen issues
        # logging.debug(
        #         "DEBUG TIMESTEPS PLANNER IS GAME FROZEN: {} OBSERVABLE TS: {} IMAGINED OBS TS: {}".format(
        #             is_agent_frozen,
        #             observable_state['timestep'],
        #             imagined_state['timestep'],
        #         )
        #     )
        # --------------------------------------------------------------------------------
        # (HACK): Testing a hypothesis.
        # if imagined_state["timestep"] == observable_state["timestep"]:
        #     observed_instances = observable_state['instances']
        #     imagined_instances = imagined_state['instances']
        # else:
        #     logging.debug("ERROR: failed to compare same timesteps. Will let it go for now.")
        #     observed_instances = observable_state['instances']
        #     imagined_instances = observable_state['instances']
        #     self.state_monitor["consistent"] = False

        # assert (
        #     imagined_state["timestep"] == observable_state["timestep"]
        # ), "Comparing different timesteps in the Planner. Observable {} vs. Theory {}".format(
        #     observable_state["timestep"],
        #     imagined_state["timestep"],
        # )
        # --------------------------------------------------------------------------------

        if imagined_state["timestep"] == observable_state["timestep"]:
            observed_instances = observable_state['instances']
            imagined_instances = imagined_state['instances']

            if not is_agent_frozen:
                self.evaluate_instances_consistency(
                    observed_instances, imagined_instances, current_timestep
                )
                self.update_deltas(current_timestep, game_desc)
                self.verify_event_consistency()
                self.verify_class_category_consistency()
                inconsistency_log(self.state_monitor)

        else:
            logging.debug("ERROR: failed to compare same timesteps. Will let it go for now.")
            self.state_monitor["consistent"] = False


    def controller_update(
        self, observable_states, imagined_states, game_desc, is_agent_frozen, unfreeze_ready
    ):
        if len(imagined_states) <= 2:
            return

        self.generate_class_categories_from_description(game_desc)

        observable_state = observable_states[-1][0]
        if unfreeze_ready:
            imagined_state = imagined_states[len(imagined_states) - 2]
        else:
            imagined_state = imagined_states[len(imagined_states) - 1]
        current_timestep = observable_state["timestep"]

        if imagined_state["timestep"] == observable_state["timestep"]:
            observed_instances = observable_state["instances"]
            imagined_instances = imagined_state["instances"]

            if not is_agent_frozen:
                self.evaluate_instances_consistency(
                    observed_instances, imagined_instances, current_timestep
                )
                self.update_deltas(current_timestep, game_desc)

                self.verify_event_consistency()
                self.verify_class_category_consistency()
                # self.verify_condition_and_effect_consistency(observable_states, imagined_states)
                self.run_condition_consistency_check(observable_states, imagined_states)
                self.find_curiosity_pairs_to_discard(observable_states, imagined_states)
                # inconsistency_log(self.state_monitor)

        else:
            logging.info("Controller consistency")
            logging.info("Comparing different timesteps in Controller. SAH {} vs. Theory {}".format(
                    observable_state["timestep"],
                    imagined_state["timestep"]
                )
            )



    def verify_event_consistency(self):
        """
        Add a layer of class spedific event inconsistencies.
        """
        for event, threshold in self.EVENT_THRESHOLDS.items():
            # QUESTION (Ajay): This handles the case of 'event' not being a key in state_monitor
            # which happens when game is frozen. Hope its fine to set number_of_inconsistencies to 0 when it happens.
            if event in self.state_monitor:
                number_of_inconsistencies = len(self.state_monitor[event])
            else:
                number_of_inconsistencies = 0
            if threshold < number_of_inconsistencies:
                self.state_monitor["consistent"] = False
                logging.info(
                    "Inconsistency in {} surpassed threshold ({}): {}.".format(
                        event, threshold, number_of_inconsistencies
                    )
                )

    def verify_class_category_consistency(self):
        """
        Check if the mean object position error surpasses a threshold.
        ---
        TODO: I feel this should be done at an object level rather than at
        the class level.
        """
        for class_category, info in self.class_categories.items():
            mean_distance = np.mean(self.state_monitor[class_category])
            if info["threshold"] < mean_distance:
                self.state_monitor["consistent"] = False
                logging.info(
                    "Inconsistency in {} surpassed threshold ({}): {}.".format(
                        class_category, info["threshold"], mean_distance
                    )
                )

    def find_curiosity_pairs_to_discard(self, observable_states, imagined_states):
        """
        Count the number of times we have seen each collision occur in the plan but
        not occur in game. When a pair exceeds a threshold (MISSING_COLISSION_COUNT_THRESHOLD)
        add to set of pairs_to_discard. LAstly, check which curiosity pairs are in the
        set of pairs to discard and remove them from the curiosity pairs of interest.
        """
        self.missing_pairs = Counter()
        for timestep, event_info in self.missing_events.iteritems():
            for name, params in event_info["missing_conditions"]:
                if len(set(params).intersection(self.state_monitor["inconsistent_ids"])) == 0:
                    self.missing_pairs[str(params)] += 1
                    self.missing_pairs[str(list(reversed(list(params))))] += 1

        # Now check for threshold
        for pair, count in self.missing_pairs.most_common():
            if count >= self.CONSISTENCY_PARAMS["MISSING_COLISSION_COUNT_THRESHOLD"]:
                self.pairs_to_discard.add(pair)

        # Check whether we want to remove pair.
        for curiosity_pair in self.metacontroller.agent.curiosity.class_pairs_of_interest:
            if str(curiosity_pair) in self.pairs_to_discard:
                self.metacontroller.agent.curiosity.discarded_curiosity_pairs.add(curiosity_pair)
                self.pairs_discarded.add(curiosity_pair)

        # NOTE(JP): uncomment to debug curiosity pairs to discard.
        # logging.debug("Pairs discarded: {}".format(self.pairs_discarded))
        # logging.debug("Pairs to discard: {}".format(self.pairs_to_discard))
        # logging.debug("missing_pairs: {}".format(self.missing_pairs))

    def run_condition_consistency_check(self, observable_states, imagined_states):
        """
        Find missing conditions and effects that were imagined in the plan
        but not ocurred in the game.
        """
        def extract(imagined_state, key):
            t = imagined_state["timestep"]
            return imagined_state[key][t] if t in imagined_state[key].keys() else set()

        # Exit if there are no available states.
        if len(observable_states) == 0 or len(imagined_states) == 0:
            return

        for imagined_state in imagined_states:
            timestep = imagined_state["timestep"]
            if timestep < len(observable_states):
                imagined_conditions = extract(imagined_state, "ground_truth_conditions")
                imagined_effects = extract(imagined_state, "ground_truth_effects")
                observable_state, _ = observable_states[timestep]
                self.missing_events[timestep] = {
                    "missing_conditions": imagined_conditions - observable_state["detected_conditions"],
                    "missing_effects": imagined_effects - observable_state["detected_effects"],
                }
                # --------------------------------------------------
                # NOTE(JP):
                # Count how many times there was a subgoal reached
                # that didn't materialize.
                # --------------------------------------------------
                self.num_unreached_subgoals = 1 # NOTE(JP): something to change.
                self.metacontroller.set_num_unreached_subgoals(
                    self.num_unreached_subgoals
                )

    # Private
    # -----

    def generate_class_categories_from_description(self, game_desc):
        """Get entities from VGDL description using parser."""
        object_classes = self.metacontroller.object_classes

        self.player_class = [object_classes['agent_class'] if 'agent_class' in object_classes else None]
        self.things_we_shoot = player_emit_params(game_desc)
        self.moving_classes = get_moving_classes(game_desc)
        self.dangerous_classes = dangerous_classes(game_desc)

        # create a set from all classes in a category
        classes_in_a_category = set(self.player_class) \
            | set(self.things_we_shoot) \
            | set(self.moving_classes) \
            | set(self.dangerous_classes)
        all_classes = set(get_all_classes(game_desc))
        self.other_classes = all_classes - classes_in_a_category - set(["Blank"])

        self.class_categories = {
            "player": {
                "threshold": self.CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"]["player"],
                "classes": self.player_class,
            },

            "dangerous_classes": {
                "threshold": self.CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"][
                    "dangerous_classes"
                ],
                "classes": self.dangerous_classes,
            },
            "things_we_shoot": {
                "threshold": self.CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"][
                    "things_we_shoot"
                ],
                "classes": self.things_we_shoot,
            },
            "moving_classes": {
                "threshold": self.CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"][
                    "moving_classes"
                ],
                "classes": self.moving_classes,
            },
            "other": {
                "threshold": self.CONSISTENCY_PARAMS["DISTANCE_THRESHOLD"]["other"],
                "classes": self.other_classes
            },
        }


    def evaluate_instances_consistency(
        self, observed_instances, theory_instances, current_timestep
    ):
        """Identify consistency for instance in observed state vs theory state.

        Args:
            observed_instances (dict): instances in observed state.
            theory_instances (dict): instances in theory state.
            current_timestep (int): game timestep.
        """

        self.class_deltas = defaultdict(lambda: [])
        self.object_deltas = defaultdict(lambda: defaultdict(int))
        self.state_monitor = {}
        self.state_monitor["inexistence"] = []
        self.state_monitor["appearance"] = []
        self.state_monitor["disappearance"] = []
        self.state_monitor["class_mismatch"] = []
        self.state_monitor["inconsistent_ids"] = set()
        self.state_monitor["consistent"] = True
        self.state_monitor["num_unreached_subgoals"] = 0
        observed_and_theory_instances = set(
            observed_instances.keys() + theory_instances.keys()
        )

        for instance_id in observed_and_theory_instances:

            exists_in_both_states = self.existence_check(
                observed_instances, theory_instances, instance_id
            )
            if not exists_in_both_states:
                continue

            observed_class_name = observed_instances[instance_id]["name"]
            theory_class_name = theory_instances[instance_id]["name"]

            consistent_class_in_both_states = self.class_check(
                observed_class_name, theory_class_name, instance_id
            )
            if not consistent_class_in_both_states:
                continue

            instance_position_delta = distance.euclidean(
                observed_instances[instance_id]["position"],
                theory_instances[instance_id]["position"],
            )
            self.category_check(
                instance_id, observed_class_name, instance_position_delta
            )

            self.object_deltas[instance_id][current_timestep] = instance_position_delta
            self.class_deltas[observed_class_name].append(instance_position_delta)

    def existence_check(self, observed_instances, theory_instances, instance_id):
        """Helper function that checks if an object (identified by instance_id) has the same
        status (existence) in two states.
        """
        exists_in_both_states = True
        # object exists in real_state but not in theory_state
        if (instance_id not in observed_instances) and (
            instance_id not in theory_instances
        ):
            self.state_monitor["inexistence"].append(instance_id)
            exists_in_both_states = False

        if (instance_id not in observed_instances) and (
            instance_id in theory_instances
        ):
            self.state_monitor["disappearance"].append(instance_id)
            exists_in_both_states = False

        if (instance_id in observed_instances) and (
            instance_id not in theory_instances
        ):
            self.state_monitor["appearance"].append(instance_id)
            exists_in_both_states = False

        # elif (instance_id in state1['instances']) != (instance_id in state2['instances']):
        # return True
        return exists_in_both_states

    def class_check(self, observed_class_name, theory_class_name, instance_id):
        consistent_class_in_both_states = True
        if observed_class_name != theory_class_name:
            self.state_monitor["class_mismatch"].append(instance_id)
            consistent_class_in_both_states = False
        return consistent_class_in_both_states

    def category_check(self, instance_id, observed_class_name, instance_position_delta):
        for class_category, info in self.class_categories.items():
            if class_category not in self.state_monitor.keys():
                self.state_monitor[class_category] = []
            if observed_class_name in info["classes"]:
                self.state_monitor[class_category].append(instance_position_delta)
                if  self.class_categories[class_category]["threshold"] < instance_position_delta:
                    self.state_monitor["consistent"] = False
                    self.state_monitor["inconsistent_ids"].add(instance_id)

    def update_deltas(self, current_timestep, game_desc):
        """Calculate average delta for each class and store with corresponding timestep

        TODO: write an complementary information on this function is the most important
        one of the class. Question that we want answered:
            what are deltas?
            what types of errors are we accounting for postion and presence?

        Args:
            observable_state (dict): a description of the actual state.
            theory_state (dict): a description of the theory (simulated) state.
        """
        for class_name, class_delta_values in self.class_deltas.iteritems():
            class_delta_mean = np.mean(self.class_deltas[class_name])
            self.delta_classes_to_timesteps[class_name][current_timestep][
                "delta"
            ] = class_delta_mean
            self.delta_timesteps_to_classes[current_timestep][class_name][
                "delta"
            ] = class_delta_mean
            # update deltas for each controller assigned to a class
            self.update_controller_deltas(
                class_name, current_timestep, game_desc, class_delta_mean
            )
            # update normalized deltas

    def update_controller_deltas(
        self, class_id, current_timestep, game_desc, class_delta_mean
    ):
        """Updates delta values for each controller assigned to a class
        """
        class_key = get_class_key(class_id, game_desc)
        current_clazz = game_desc["descriptions"]["classes"][class_key]

        if "controller" in current_clazz["props"].keys():
            controller_name = current_clazz["props"]["controller"]["name"]
            controller_params = tuple(current_clazz["props"]["controller"]["params"])
            action_set = current_clazz["props"]["actionset"]["name"]
            hashed_controller = tuple((controller_name, controller_params, action_set))
        else:
            hashed_controller = "None"

        # keep track of every controller assigned to a given class
        if class_id in self.classes_controllers.keys():
            if hashed_controller != self.classes_controllers[class_id][-1]:
                self.delta_classes_to_controllers[class_id][hashed_controller] = {}
                self.classes_controllers[class_id].append(hashed_controller)
        else:
            self.classes_controllers[class_id] = [hashed_controller]

        self.delta_classes_to_timesteps[class_id][current_timestep][
            "controller"
        ] = hashed_controller
        self.delta_timesteps_to_classes[current_timestep][class_id][
            "controller"
        ] = hashed_controller
        self.delta_classes_to_controllers[class_id][hashed_controller][
            current_timestep
        ] = class_delta_mean
        self.update_final_deltas(class_id, current_timestep, hashed_controller)

    def update_final_deltas(self, class_id, current_timestep, hashed_controller):
        """Update classes_to_controllers_final_deltas attribute.
        """
        current_controllers_deltas = []
        final_delta_for_class = 0
        for class_controller, class_delta_values in self.delta_classes_to_controllers[
            class_id
        ].iteritems():
            if hashed_controller == class_controller:
                for ts, delta in self.delta_classes_to_controllers[class_id][
                    class_controller
                ].iteritems():
                    current_controllers_deltas.append(delta)
                final_delta_for_class = np.mean(current_controllers_deltas)
                self.classes_to_final_deltas[class_id].append(final_delta_for_class)
                if class_id not in self.classes_to_controllers_final_deltas.keys():
                    self.classes_to_controllers_final_deltas[class_id] = {}
                self.classes_to_controllers_final_deltas[class_id][
                    hashed_controller
                ] = final_delta_for_class




####################
#                  #
#      Helpers     #
#                  #
####################

def get_class_key(class_id, game_desc):
    """returns game_desc class key for a given class_id
    """
    class_key = None
    all_classes = game_desc["descriptions"]["classes"]
    for clazz_key in range(len(all_classes)):
        if all_classes[clazz_key]["name"] == class_id:
            class_key = clazz_key
    return class_key


def inconsistency_log(state_monitor):
    if not state_monitor["consistent"]:
        logging.info("INCONSISTENCY")
        for instance_id in state_monitor["inconsistent_ids"]:
            logging.info("Inconsistent ID: {}".format(instance_id))


def controller_improvement_log(
    candidate_classes, classes_controllers, classes_to_controllers_final_deltas, controller_searches_for_classes
):
    """Log controller improvement for classes that changed controller
    """

    def helper(classes_controllers, classes_to_controllers_final_deltas):
        # TODO(JP) : move to afunction that handles this log.

        current_controller = classes_controllers[curr_class][-1]
        previous_controller = classes_controllers[curr_class][-2]
        current_controller_delta = classes_to_controllers_final_deltas[curr_class][
            current_controller
        ]
        previous_controller_delta = classes_to_controllers_final_deltas[curr_class][
            previous_controller
        ]
        controller_improvement = (
            -(
                (current_controller_delta - previous_controller_delta)
                / previous_controller_delta
            )
            * 100
        )
        logging.debug("CONTROLLER IMPROVEMENT: Class {} ".format(curr_class))
        logging.debug(
            "from controller {} and Delta {} ".format(
                previous_controller, previous_controller_delta
            )
        )
        logging.debug(
            "to controller {} and Delta  {} ".format(
                current_controller, current_controller_delta
            )
        )
        logging.debug(" Improved : {} %".format(controller_improvement))

    logging.debug("Classes_controllers")
    logging.info(classes_controllers)

    logging.debug("Number of controller search procedures per class: ")
    logging.info(controller_searches_for_classes)

    for curr_class in candidate_classes:
        if curr_class in classes_controllers.keys():
            if len(classes_controllers[curr_class]) > 1:
                helper(classes_controllers, classes_to_controllers_final_deltas)


#####################
#                   #
#        Test       #
#                   #
#####################


def main(argv):
    pass

if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
