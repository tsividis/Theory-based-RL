"""
object_count_subgoal.py
----------
Evaluate a state in terms of its proximity to a goal state in terms of object counts.

TODO: Extend to multiple classes for cases where we need to get conjuncts of classes to win

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from math import sqrt, ceil

# Third party
from absl import flags
FLAGS = flags.FLAGS
from IPython import embed

# Local
from helpers import Helpers as _Helpers
HELPERS = _Helpers()

########################
#                      #
# object_count_subgoal #
#                      #
########################


class ObjectCountSubgoal:
    def __init__(self, heuristic_name, heuristic_params):
        """

        Attributes:
            name: name of heuristic in this case "object_count_subgoal".
            planning_mode: exploration, short or long term planning mode.
            initial_state: planning episode initial game state.
            win_associated_subgoal_classes: A list of tuples with parameters of winning
                count subgoal: (class, number, condition).
            loss_associated_subgoal_classes: A list of tuples with parameters of loosing
                count subgoal: (class, number, condition).
            initial_object_counts: counts of objects of interest in init planning state.
            n_subgoal: number of subgoals reached for marking state as heuristic win.

        Public functions:
            __call__: Compute heuristic value for ObjectCountSubgoal.
            extract_initial_counts: Get counts for initial planning state.
            compute_subgoal_distance_for_class: Compute value of state according to
                object count subgoals.

        """
        self.name = heuristic_name
        self.planning_mode = heuristic_params["planning_mode"]
        self.initial_state = heuristic_params["initial_state"]
        self.win_associated_subgoal_classes = heuristic_params[
            "win_associated_subgoal_classes"
        ]
        self.loss_associated_subgoal_classes = heuristic_params[
            "loss_associated_subgoal_classes"
        ]
        self.initial_object_counts = {}
        # self.n_subgoal = heuristic_params['object_count_n_subgoals']
        self.extract_initial_counts()

    def __call__(self, state):
        """Compute heuristic value for ObjectCountSubgoal.

        Determine how much progress has been achieved in the different count
        subgoals. Return whether a subgoal has been reached as well as accumulated
        value.

        Args:
            state: description of game state.

        Returns:
            heuristic_thinks_is_win: True, for subgoal reached. False, otherwise.
            value: average value for rollout.
        """
        win = False
        val = 0
        subgoals_reached = []
        for subgoal_tuple in self.win_associated_subgoal_classes:
            subgoal_win, added_val = self.compute_subgoal_distance_for_class(state, subgoal_tuple)
            if subgoal_win:
                subgoals_reached.append(("ObjectCountSubgoal", subgoal_tuple))
                print "found subgoal win for", subgoal_tuple
            win = win or subgoal_win
            val += added_val

        return win, val, subgoals_reached

    def extract_initial_counts(self):
        """Get counts for intial planning state.

        Intial state is used for reference. Helps compute value depending on how much
        progress we have done in each object count subgoal.
        """
        for subgoal_tuple in (self.win_associated_subgoal_classes + self.loss_associated_subgoal_classes):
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
        name, desired_count, comparison_operator = subgoal_tuple
        object_count = HELPERS.count_instances_in_state(state, name)
        single_subgoal_val = float(1.0) / max([object_count, 1])
        # val = 1. / max([abs(object_count - desired_count), 1]) # avoid dividing by zero
        n_subgoal = ceil(sqrt(object_count))
        # n_subgoal = 1

        val = 0
        subgoal_win = False
        ## compute subgoal value for class
        if comparison_operator == "eq":
            if object_count == desired_count:
                subgoal_win = True
            elif self.planning_mode == "short-term":
                if object_count < self.initial_object_counts[name]:
                    dif = self.initial_object_counts[name] - object_count
                    val += dif * single_subgoal_val
                    if object_count <= self.initial_object_counts[name] - n_subgoal:
                        subgoal_win = True
        else:
            raise NotImplementedError

        return subgoal_win, val
