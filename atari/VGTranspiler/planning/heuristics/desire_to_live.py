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

# Third party
from IPython import embed
from absl import logging


#####################
#                   #
#    DesireToWin    #
#                   #
#####################


class DesireToLive:
    """
     A class that evaluates whether a state is lost and gives it a low heuristic value

    Attributes:
        name: name of heuristic in this case "desire_to_lose".
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.heuristic_params = heuristic_params

    def __call__(self, state):
        """Return value associated to win state.

        Args:
            state: description of game state.

        Return:
            win: True, for subgoal reached. False, otherwise.
            value: value associated to win state.
        """
        subgoals_reached = []
        heuristic_loss_in_state = False
        object_classes = self.heuristic_params["object_classes"]
        player_class = object_classes['agent_class'] if 'agent_class' in object_classes else None

        # Loose a life
        ground_truth_effects = state["ground_truth_effects"]
        for timestep, effects in ground_truth_effects.iteritems():
            for effect in effects:
                if was_agent_killed(effect, player_class):
                    heuristic_loss_in_state |= True
                    subgoals_reached.append(("DesireToLive/AgentKilled"))

                if was_loss_of_life_detected(effect):
                    heuristic_loss_in_state |= True
                    subgoals_reached.append(("DesireToLive/LossOfLife"))

                if was_agent_killed(effect, player_class):
                    heuristic_loss_in_state |= True
                    subgoals_reached.append(("DesireToLive/LoseGame"))

        if state["lost"]:
            heuristic_loss_in_state |= state["lost"]
            subgoals_reached.append(("DesireToLive/SimulatorLoss"))

        heuristic_value = -1 if heuristic_loss_in_state else 0
        return False, heuristic_value, subgoals_reached, heuristic_loss_in_state


def was_loss_of_life_detected(effect):
    return effect[0] == "LossOfLife"

def was_lose_game_detected(effect):
    return effect[0] == "LoseGame"

def was_agent_killed(effect, player_class):
    return effect[0] == "Kill" and effect[1][0] == player_class