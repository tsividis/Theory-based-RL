"""
goal_gradient.py
----------
If I want X to contact Y -> What is the value associated to the current distance of X and Y.

NOTE: For later, the value is scaled by number of objects.
"""
#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third party
from IPython import embed

# Local
from helpers import Helpers as _Helpers
HELPERS = _Helpers()

#####################
#                   #
#    GoalGradient   #
#                   #
#####################


class GoalGradient:
    """
    A class that computes value for states according to positive and negative reward
    associated with object classes and distance between the player and the objects.

    Attributes:
        name: name of heuristic in this case "goal_gradient".
        win_associated_goal_gradient_classes: classes of objects that player should move
            towards to.
        loss_associated_goal_gradient_classes: classes of objects that player should
            away from.
        all_class_pairs_of_interest: all classes of interest (positive and negative).

    Public functions:
        __call__: Accumulate goal gradient of class pairs of interest.
        custom_goal_gradient: function for computing value between position of interest
            and players.
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.win_associated_goal_gradient_classes = heuristic_params[
            "win_associated_goal_gradient_classes"
        ]
        self.loss_associated_goal_gradient_classes = heuristic_params[
            "loss_associated_goal_gradient_classes"
        ]
        self.all_class_pairs_of_interest = set(
            self.win_associated_goal_gradient_classes
        ).union(set(self.loss_associated_goal_gradient_classes))

        ## Modifiers
        self.win_class_mod = heuristic_params["goal_gradient_win_class_mod"]
        self.loss_class_mod = heuristic_params["goal_gradient_loss_class_mod"]

    def __call__(self, state):
        """Accumulate goal gradient of class pairs of interest.

        Args:
            state: description of game state.

        Return:
            win: True, for subgoal reached. False, otherwise.
            value: accumulated goal gradient value for state.
        """
        modifiers = self.get_modifiers(state)

        val = 0
        for i1 in state["instances"].values():
            for i2 in state["instances"].values():
                if id(i1) != id(i2):
                    i1_name, i2_name = i1["name"], i2["name"]
                    if (i1_name, i2_name) in self.all_class_pairs_of_interest:
                        distance = HELPERS.distance_between_positions(
                            i1["position"], i2["position"]
                        )
                        inverse_distance = pow(distance, -1)
                        for pairs, mod in modifiers:
                            mult = mod if (i1_name, i2_name) in pairs else 0
                            val += mult * inverse_distance

        win = False
        return win, val

    def custom_goal_gradient(
        self, state, positions_of_interest, instance_of_interest="Player"
    ):
        """Helper function for computing value between position of interest and players.

        Compute value by measuring closeness from player (or other instance) to
        positions of interest, return accumulate value for particuar state.

        Args:
            state: description of game state.

        Return:
            value: accumulated value for state.
        """
        val = []

        instance_position = HELPERS.get_instance_position(
            state, instance_of_interest
        )

        if instance_position != None:
            for poi in positions_of_interest:
                distance = HELPERS.distance_between_positions(instance_position, poi)
                inverse_distance = pow(distance, -1)
                # Move to hyperparameters
                custom_goal_gradient = 1
                val.append(custom_goal_gradient * inverse_distance)

        return max(val) if val else 0

    def get_modifiers(self, state):
        """Get modifiers"""
        win_instance_count = 0
        for win_clause in self.win_associated_goal_gradient_classes:
            win_instance_count += HELPERS.count_instances_in_state(state, win_clause[0])
        win_mod = self.win_class_mod / max(
            [win_instance_count, 1]
        )  # avoid dividing by zero

        modifiers = [
            (self.win_associated_goal_gradient_classes, win_mod),
            (self.loss_associated_goal_gradient_classes, self.loss_class_mod),
        ]
        return modifiers
