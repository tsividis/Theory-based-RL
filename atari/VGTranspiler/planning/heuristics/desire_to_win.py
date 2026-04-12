"""
desire_to_win.py
----------
Simply evaluates whether a state is won and gives it a high heuristic value

"""
#####################
#                   #
#      IMPORTs      #
#                   #
#####################

#####################
#                   #
#    DesireToWin    #
#                   #
#####################


class DesireToWin:
    """
     A class that evaluates whether a state is won and gives it a high heuristic value

    Attributes:
        name: name of heuristic in this case "desire_to_win".
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name

    def __call__(self, state):
        """Retun value associated to win state.

        Args:
            state: description of game state.

        Return:
            win: True, for subgoal reached. False, otherwise.
            value: value associated to win state.
        """
        win = state["won"]
        val = 1 if win else 0
        subgoals_reached = [("DesireToWin")] if win else []
        return win, val, subgoals_reached
