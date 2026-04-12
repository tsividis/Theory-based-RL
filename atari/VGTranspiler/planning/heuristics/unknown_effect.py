
"""
unknown_effect.py
-----
Assign value states with unknown_effects detected. We are interested in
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


class UnknownEffect(object):
    """
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.heuristic_params = heuristic_params
        self.unknown_effects_to_avoid = heuristic_params['unknown_effects_to_avoid']
        self.unknown_effects_of_interest = heuristic_params['unknown_effects_of_interest']


    def __call__(self, state, classes_of_interest=[], rules=[]):
        subgoals_reached = []
        heuristic_value = 0
        heuristic_win = False
        heuristic_loss = False

        ground_truth_effects = state["ground_truth_effects"]
        for timestep, effects in ground_truth_effects.iteritems():
            for effect in effects:
                if effect[0] == "Unknown":
                    # if effect in self.unknown_effects_to_avoid:
                    #     subgoals_reached.append(("UnknownEffect/Avoid", effect))
                    #     heuristic_loss = True

                    # if effect in self.unknown_effects_of_interest:
                    #     subgoals_reached.append(("UnknownEffect/Interst", effect))
                    #     heuristic_win = True
                    #     heuristic_value += 1
                    subgoals_reached.append(("UnknownEffect/Avoid", effect))
                    heuristic_value -= 1

        heuristic_win_in_state = heuristic_win and not heuristic_loss
        # if heuristic_loss: heuristic_value = -1
        return False, heuristic_value, subgoals_reached, False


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