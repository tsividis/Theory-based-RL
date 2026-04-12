"""
hyperaggression_subgoal.py
----------

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import random

# Third party libraries
from absl import logging

########################
#                      #
# object_count_subgoal #
#                      #
########################

class HyperaggressionSubgoal(object):
    """Heuristic that identifies when a hyperaggression subgoal is reached.
    """

    def __init__(self, heuristic_name, heuristic_params):
        """

        Attributes:
            name: name of heuristic in this case "hyperaggression_subgoal".

        Public functions:
            __call__: Compute heuristic value for ObjectCountSubgoal and return win if in short-term

        """
        self.name = heuristic_name
        self.initial_state = heuristic_params['initial_state']
        self.hyperaggressive_mode = heuristic_params['hyperaggressive_mode']
        self.hyperaggressive_subgoal_classes = heuristic_params['hyperaggressive_curiosity_termination_goals']
        self.initial_object_counts = {}
        self.extract_initial_counts()


    def __call__(self, state, classes_of_interest=[], rules=[]):
        """
        Args:
            state: description of game state.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value:
        """
        win = False
        val = 0
        subgoals_reached = []
        subgoal_win_descriptions = []
        conditions_observed = set()
        classes_that_we_affected = set()

        for _, v in state["ground_truth_conditions"].iteritems():
            for c in v:
                conditions_observed.add(c)
                c1, c2 = c[1]
                if c1 in classes_of_interest or c2 in classes_of_interest:
                    if c1 not in classes_of_interest:
                        classes_that_we_affected.add(c1)
                    if c2 not in classes_of_interest:
                        classes_that_we_affected.add(c2)

        if self.hyperaggressive_mode and random.random() > .5:
            for subgoal_tuple in self.hyperaggressive_subgoal_classes:
                subgoal_win, added_val = self.compute_subgoal_distance_for_class(state, subgoal_tuple)

                if (
                    subgoal_win
                    and class_of_interest_triggered_rule(subgoal_tuple[0], classes_of_interest, rules)
                    and subgoal_tuple[0] in classes_that_we_affected
                ):
                    subgoals_reached.append(("HyperaggressionSubgoal", subgoal_tuple))
                    subgoal_win_descriptions.append("found aggressive curiosity termination subgoal win for HyperaggressionSubgoal: {}".format(subgoal_tuple))
                    win |= subgoal_win
                    aggressive_heuristic = added_val
                    val += aggressive_heuristic
                    logging.info("AGGRESSION HEURISTIC({}): {}".format(subgoal_win, aggressive_heuristic))


        # if subgoal_win_descriptions:
        #     logging.debug("="*15 + " Subgoals found in state " + "="*15)
        #     for elem in subgoal_win_descriptions:
        #         logging.debug(elem)
        #     logging.info(state["ground_truth_conditions"])

        return win, val, subgoals_reached


    def compute_subgoal_distance_for_class(self, state, subgoal_tuple):
        """
        """
        name, desired_count, comparison_operator = subgoal_tuple
        object_count = count_instances_in_state(state, name)
        distance = abs(object_count - desired_count)
        if distance != 0:
            val = 1. / distance
        else:
            val = 1.

        subgoal_win = False

        if object_count < self.initial_object_counts[name]:
            subgoal_win = True

        return subgoal_win, val


    def extract_initial_counts(self):
        """Get counts for initial planning state.

        Initial state is used for reference. Helps compute value depending on how much
        progress we have done in each object count subgoal.
        """
        for subgoal_tuple in set(self.hyperaggressive_subgoal_classes):
            name = subgoal_tuple[0]
            initial_count = count_instances_in_state(self.initial_state, name)
            self.initial_object_counts[name] = initial_count
# Helpers
# -----

def count_instances_in_state(state, name):
    return len(get_instances_in_state(state, name))

def get_instances_in_state(state, name):
    return {k: v for k, v in state['instances'].items() if v['name'] == name}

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
