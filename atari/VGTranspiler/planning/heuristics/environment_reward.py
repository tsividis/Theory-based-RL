
"""
Environment_reward.py
-----
Identify Environment reward subgoal.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third Party
from absl import app
from absl import flags
from absl import logging


class EnvironmentReward(object):
    """Heuristics that identifies an Environment Reward subgoal.
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name

    def __call__(self, state, classes_of_interest=[], rules=[]):
        heuristic_win = False
        heuristic_win_in_state = False
        heuristic_loss = False
        heuristic_value = 0
        subgoals_reached = []

        ground_truth_effects = state["ground_truth_effects"]

        for timestep, effects in ground_truth_effects.iteritems():
            for effect in effects:
                if effect[0] == "Reward" and effect[1][0] >= 0:
                    if class_of_interest_triggered_rule(effect, classes_of_interest, rules):
                        heuristic_win |= True
                        logging.info("Found positive EnvironmentReward: {}".format(effect))
                        subgoals_reached.append(("EnvironmentReward", effect))
                        heuristic_value += effect[1][0]
                elif effect[0] == "Reward" and effect[1][0] < 0:
                    heuristic_loss |= True
                    logging.info("Found negative EnvironmentReward: {}".format(effect))

        heuristic_win_in_state = heuristic_win and not heuristic_loss
        if heuristic_loss: heuristic_value = -1
        return heuristic_win_in_state, heuristic_value, subgoals_reached, heuristic_loss

# Helper
# -----

def class_of_interest_triggered_rule(effect, classes_of_interest, rules):
    """
    Verify that one of the classes of interest (from rollout) triggered the rule that
    resulted in a Reward.

    TODO(JP): Test that this actually works.
    """

    # Base case: we are not inside rollout.
    if len(classes_of_interest) == 0 and len(rules) == 0:
        return True

    # Was rule trigerred by a collision of a class of interest?
    for rule in rules:
        if effect in rule["effects"]:
            for condition in rule["conditions"]:
                if condition["name"] == "Collision":
                    c1, c2 = condition["params"]
                    if c1 in classes_of_interest or c2 in classes_of_interest:
                        return True

    # NOTE(JP): Rule was not triggered by collision of class of interest.
    logging.debug("FLAG002: Subgoal not triggered by projectile (in rollout)")
    return False