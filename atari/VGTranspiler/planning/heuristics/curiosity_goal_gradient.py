"""
curiosity_goal_gradient.py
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


##############################
#                            #
#  curiosity_goal_gradient   #
#                            #
##############################


class CuriosityGoalGradient:
    """
    A class that computes value for states according to positive and negative reward
    associated with object classes and distance between the player and the objects.

    Attributes:
        name: name of heuristic in this case "curiosity_goal_gradient".
        all_class_pairs_of_interest: all classes of interest that the player wants to witness collisions for

    Public functions:
        __call__: Accumulate goal gradient of class pairs of interest.
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.projectiles_shot_by_player = heuristic_params["projectiles_shot_by_player"]
        possible_class_pairs = (
            heuristic_params["curiosity_class_pairs"]
            + heuristic_params["curiosity_termination_class_pairs"]
        )
        class_pairs_excluding_projectiles_shot_by_player = [
            pair
            for pair in possible_class_pairs
            if not any(
                [projectile in pair for projectile in self.projectiles_shot_by_player]
            )
        ]
        self.all_class_pairs_of_interest = set(
            class_pairs_excluding_projectiles_shot_by_player
        )

    def __call__(self, state):
        """Accumulate goal gradient of class pairs of interest.

        Args:
            state: description of game state.

        Return:
            win: True, for subgoal reached. False, otherwise.
            value: accumulated goal gradient value for state.
        """
        val = 0
        for i1 in state["instances"].values():
            for i2 in state["instances"].values():
                # If one of the objects is an object we shoot then don't include it in goal gradient.
                if (
                    i1["name"] in self.projectiles_shot_by_player
                    or i2["name"] in self.projectiles_shot_by_player
                ):
                    continue

                if id(i1) != id(i2):
                    i1_name, i2_name = i1["name"], i2["name"]
                    if (i1_name, i2_name) in self.all_class_pairs_of_interest:
                        distance = HELPERS.distance_between_positions(
                            i1["position"], i2["position"]
                        )
                        inverse_distance = pow(distance, -1)
                        val += inverse_distance

        win = False
        return win, val
