"""
object_of_interest.py
-----
Identify when an object of interest exists in the game.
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

# Local
from future_prediction import check_poi_conditions


class ObjectOfInterest(object):
    """Heuristics that identifies when an object of interest exists.
    """

    def __init__(self, heuristic_name, heuristic_params):
        self.name = heuristic_name
        self.heuristic_params = heuristic_params

    def __call__(self, state):
        object_found = False
        object_classes = self.heuristic_params["object_classes"]
        ball = object_classes['ball_class'][0] if 'ball_class' in object_classes else None

        for obj_id, obj in state["instances"].iteritems():
            if obj["name"] == ball:
                if check_poi_conditions(self.heuristic_params):
                    return False, 1
        return False, 0