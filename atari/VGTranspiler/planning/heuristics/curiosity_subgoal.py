"""
curiosity_subgoal.py
----------
Identify states where curiosity goals are met.

TODO: class docstring.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import random

# Third party
from absl import logging
from IPython import embed

# Local
from helpers import Helpers as _Helpers
HELPERS = _Helpers()
from heuristic_constants import INTERACTION_TYPES
########################
#                      #
# object_count_subgoal #
#                      #
########################

class CuriositySubgoal(object):
    """Heuristic that identifies when a curiosity subgoal is reached.
    """

    def __init__(self, heuristic_name, heuristic_params):
        """

        Attributes:
            name: name of heuristic in this case "object_count_subgoal".
            planning_mode: exploration, short or long term planning mode.
            initial_state: planning episode initial game state.
            curiosity_class_pairs: classes whose collisions the agent is curious about

        Public functions:
            __call__: Compute heuristic value for ObjectCountSubgoal and return win if in short-term

        """
        self.name = heuristic_name
        self.planning_mode = heuristic_params['planning_mode']
        self.hyperaggressive_mode = heuristic_params['hyperaggressive_mode']
        self.initial_state = heuristic_params['initial_state']
        self.win_associated_subgoal_classes = heuristic_params['curiosity_termination_goals']
        self.hyperaggressive_subgoal_classes = heuristic_params['hyperaggressive_curiosity_termination_goals']
        self.curiosity_class_pairs = heuristic_params['curiosity_class_pairs']
        self.initial_object_counts = {}
        self.extract_initial_counts()

    def __call__(self, state, classes_of_interest=[], rules=[]):
        """Compute heuristic value for ObjectCountSubgoal.

        Determine how much progress has been achieved in the different count
        subgoals. Return whether a subgoal has been reached as well as accumulated
        value.

        Termination and hyperaggressive subgoals have the following structure:
            (destructible_class, hypothesized_number, 'eq')


        Args:
            state: description of game state.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value: average value for rollout.
        """
        win = False
        val = 0
        subgoals_reached = []
        subgoal_win_descriptions = []

        # TODO(JP): We need to verify that the termination condition is triggered by a
        # a condition we actually have control over.

        # classes that were involved in a collision with one of the objects of interest: agent, ball and bullet.
        # conditions = c for c in state["ground_truth_conditions"]
        # classes_involved_in_collision =
        conditions_observed = set()
        classes_that_we_affected = set()
        # if len(state["ground_truth_conditions"]) > 0 and len(classes_of_interest) >0:
        #     embed()

        for _, v in state["ground_truth_conditions"].iteritems():
            for c in v:
                conditions_observed.add(c)
                c1, c2 = c[1]
                if c1 in classes_of_interest or c2 in classes_of_interest:
                    if c1 not in classes_of_interest:
                        classes_that_we_affected.add(c1)
                    if c2 not in classes_of_interest:
                        classes_that_we_affected.add(c2)

        # if len(classes_of_interest) > 0:
            # embed()
            # if len(classes_that_we_affected) > 0:
            #     embed()

        # Collision of class pair of interest
        # -----
        for class_pair in self.curiosity_class_pairs:
            # NOTE(JP): Inside rollout.
            subgoal_win = HELPERS.does_interaction_of_interest_happen_to_classes_in_state(
                state, 'Contact', class_pair[0], class_pair[1]
            )

            if subgoal_win and not does_curiosity_class_pairs_include_class_of_interest(class_pair, classes_of_interest, rules):
                logging.debug("FLAG001: Subgoal reached but not associated with projectile (in rollout). Class pairs: {}. Interest: {}".format(class_pair, classes_of_interest))
                continue

            if subgoal_win:
                subgoals_reached.append(("CuriositySubgoal/CuriosityCollision", class_pair))
                subgoal_win_descriptions.append(
                    "found curiosity subgoal win for CuriositySubgoal: {}".format(class_pair)
                )
            win |= subgoal_win
            val += 0 ## TODO: This should have some actual value

        # Hypothesized termination conditions
        # -----

        for subgoal_tuple in self.win_associated_subgoal_classes:
            subgoal_win, added_val = self.compute_subgoal_distance_for_class(state, subgoal_tuple)
            if subgoal_win and class_of_interest_triggered_rule(subgoal_tuple[0], classes_of_interest, rules):
                subgoals_reached.append(("CuriositySubgoal/TerminationCondition", subgoal_tuple))
                subgoal_win_descriptions.append("found curiosity termination subgoal win for CuriositySubgoal: {}".format(subgoal_tuple))
                win |= subgoal_win
                val += added_val


        # AGGRESIVE_HEURISTIC_WEIGHT = 50001.
        # if self.hyperaggressive_mode and random.random() > .5:
        #     for subgoal_tuple in self.hyperaggressive_subgoal_classes:
        #         subgoal_win, added_val = self.compute_subgoal_distance_for_class(state, subgoal_tuple)

        #         if (
        #             subgoal_win
        #             and class_of_interest_triggered_rule(subgoal_tuple[0], classes_of_interest, rules)
        #             and subgoal_tuple[0] in classes_that_we_affected
        #         ):
        #             subgoals_reached.append(("AggressiveCondition", subgoal_tuple))
        #             subgoal_win_descriptions.append("found aggressive curiosity termination subgoal win for CuriositySubgoal: {}".format(subgoal_tuple))
        #             win |= subgoal_win
        #             aggresive_heuristic = (added_val/500.0) * AGGRESIVE_HEURISTIC_WEIGHT
        #             val += aggresive_heuristic
                # logging.info("AGGRESIVE HEURISTIC({}): {}".format(subgoal_win, aggresive_heuristic))

        # log
        # subgoal_win_descriptions = True
        # if subgoal_win_descriptions:
        #     logging.debug("="*15 + " Subgoals found in state " + "="*15)
        #     for elem in subgoal_win_descriptions:
        #         logging.debug(elem)
            # logging.info(state["ground_truth_conditions"])
        return win, val, subgoals_reached

    def extract_initial_counts(self):
        """Get counts for initial planning state.

        Initial state is used for reference. Helps compute value depending on how much
        progress we have done in each object count subgoal.
        """
        for subgoal_tuple in set(self.win_associated_subgoal_classes + self.hyperaggressive_subgoal_classes):
            name = subgoal_tuple[0]
            initial_count = HELPERS.count_instances_in_state(self.initial_state, name)
            self.initial_object_counts[name] = initial_count

    def compute_subgoal_distance_for_class(self, state, subgoal_tuple):
        """Compute value of state according to object count subgoals.

        TODO: docstring...

        Args:
            state: description of game state.
            subgoal_tuple: tuple that describes count subgoal

        Returns:
            subgoal_win: True, if hit a termination condition. False otherwise.
                NOTE: This will be determined as a function of the condition, the state,
                *and* the planning mode; some planning modes return Win upon fulfilling
                subgoals, others don't, and this is all adjudicated directly in the
                heuristic.
            val: value for state.
        ----------
            Typical usage example:
            TODO
        """
        ## compute heuristic value for class
        name, desired_count, comparison_operator = subgoal_tuple
        object_count = HELPERS.count_instances_in_state(state, name)
        distance = abs(object_count - desired_count)
        if distance != 0:
            val = 1. / distance
        else:
            val = 1.

        subgoal_win = False
        ## compute subgoal value for class
        if comparison_operator == 'eq':
            if object_count == desired_count:
                subgoal_win = True
            elif self.planning_mode == 'short-term':
                if object_count < self.initial_object_counts[name]:
                    subgoal_win = True
        else:
            raise NotImplementedError

        return subgoal_win, val


# Helpers
# -----

def does_curiosity_class_pairs_include_class_of_interest(class_pair, classes_of_interest, rules):
    if len(classes_of_interest) == 0 and len(rules) == 0:
        return True
    return class_pair[0] in classes_of_interest or class_pair[1] in classes_of_interest

def class_of_interest_triggered_rule(class_that_reduced_count, classes_of_interest, rules):
    """
    Verify that one of the classes of interest (from rollout) triggered the rule that
    resulted in a getting count closer to target.
    """
    # Base case: we are not inside rollout.
    if len(classes_of_interest) == 0 and len(rules) == 0:
        return True

    # Was rule trigerred by a collision of a class of interest?
    for rule in rules:
        for effect in rule["effects"]:
            if effect["name"] == "Kill" and effect["params"][0] == class_that_reduced_count:
                for condition in rule["conditions"]:
                    if condition["name"] == "Collision":
                        c1, c2 = condition["params"]
                        if c1 in classes_of_interest or c2 in classes_of_interest:
                            return True

    # NOTE(JP): Rule was not triggered by collision of class of interest.
    logging.debug("FLAG003: Termination hypothesis was not triggered by class of interest (in rollout)")
    return False


def does_interaction_of_interest_happen_to_classes_in_state(state, interaction_type, class1, class2=None):
    multiple_timestep_events = state['ground_truth_conditions'].values(
    ) + state['ground_truth_effects'].values()
    for timestep_events in multiple_timestep_events:
        for event in timestep_events:
            if does_interaction_of_interest_happen_to_classes_in_rule(event, interaction_type, class1, class2):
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


def count_instances_in_state(state, name):
    return len(get_instances_in_state(state, name))

def get_instances_in_state(state, name):
    return {k: v for k, v in state['instances'].items() if v['name'] == name}