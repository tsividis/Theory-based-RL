"""
metaperception.py
---
This module takes decisions regarding the representation of the game scene.
1. Simplify the scene by omiting non-relevant objects.
2. (TODO) Reduce noise in scene by omitting short-lived objects.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter
from copy import deepcopy
from IPython import embed

from absl import flags
FLAGS = flags.FLAGS

#####################
#                   #
#  Metaperception   #
#                   #
#####################

class Metaperception(object):

    def __init__(self, METAPERCEPTION_PARAMS):
        self.object_omit_count_threshold = METAPERCEPTION_PARAMS["object_omit_count_threshold"]


    def simplify_step(self, step, theory):
        """
        Simplify the scene by omitting non-relevant objects.

        Args:
            step (dict): The state (Trajectory-format) of the game.
        Returns:
            dict: The simplified state.
        """
        classes_to_omit = self.find_classes_to_omit(step, theory)
        classes_to_omit -= set(["999"])
        objects_to_omit = self.reduce_noise(step)
        objects_to_omit -= set(["999"])

        # HACK(JP)): Remove logo from freeway.
        if FLAGS.game_name == "Freeway":
            classes_to_omit.add("3000")

        simplified_step = deepcopy(step)
        simplified_step["objects"] = {}
        for _, obj in step["objects"].items():
            if (
                obj["class_id"] not in classes_to_omit and
                obj["id"] not in objects_to_omit
            ):
                simplified_step["objects"][obj["id"]] = obj

        return simplified_step

    def find_classes_to_omit(self, step, theory):
        """
        Find classes to omit. According to the following criteria:
            1. Objects that are static.
            2. Objects that are not part of a Reward or LossOfLife rule.
            3. Common objects: there are more than K objects in the state.

        TODO(JP): Need to think about how to distinguish between lines in the street
            in freeway and pellets in pacman.
        """
        classes_to_omit, class_count = find_classes_with_high_object_count(step, self.object_omit_count_threshold)
        classes_to_omit &= find_static_classes(class_count)
        # I need to see certain collisions between objects of interest and the classes otherwise we would
        # start by forgeting about the bricks in breakout.
        # classes_to_omit =- find_classes_in_reward_or_loss_of_life_rules(class_count)
        return classes_to_omit

    def reduce_noise(self, step):
        """
        Reduce noise in scene by omitting short-lived objects.
        """
        objects_to_omit = find_huge_objects(step)
        return objects_to_omit


def find_huge_objects(step):
    """Find objects that have a bounding box that cover at least half of the screen.
    """
    if FLAGS.game_name not in ['Freeway']:
        return set()
    max_width, max_height = step["width"] * 0.5, step["height"] * 0.5

    huge_objects = set()
    for _, obj in step["objects"].items():
        obj_width, obj_height = obj["bounding_box"][3], obj["bounding_box"][2]
        if obj_width > max_width and obj_height > max_height:
            huge_objects.add(obj["id"])

    return huge_objects


def find_classes_with_high_object_count(step, object_omit_count_threshold):
    """
    Find classes that have more than K objects.
    """
    # Find classes to omit
    class_count = Counter()
    for _, obj in step["objects"].items():
        class_count[obj["class_id"]] += 1

    # find a set of classes that have more tha K objects
    classes_with_high_object_count = set()
    for class_id, count in class_count.items():
        if count > object_omit_count_threshold:
            classes_with_high_object_count.add(class_id)

    # HACK: Should only return classes_with_high_object_count
    return classes_with_high_object_count, class_count


def find_static_classes(class_count):
    """
    Find classes that have more than K objects.
    """


    # # Make non-moving stuff static.
    # static_classes = []
    # for class_name in get_leaf_class_names(theory):
    #     if class_name not in self.classes_that_move and not self.class_movement[class_name]["did_class_move"]:
    #         static_classes.append(class_name)

    # HACK(JP): returning all classes for now.
    return set(class_count.keys())
    # return list of classes that have more than K objects

def find_classes_in_reward_or_loss_of_life_rules(class_count):
    """
    Find classes that are part of a Reward or LossOfLife rule.
    """
    # Get the classes that are included inn the rules that have a Reward or
    # LossOfLife effect.
    # classes_in_reward_or_loss_of_life_rules = set()
    # for r in rules:
    #     if r.effect == "Reward" or r.effect == "LossOfLife":
    #         if False:
    #             classes_in_condition = rule.condition.get_classes()
    #             classes_in_reward_or_loss_of_life_rules.add(classes_in_condition)



    # HACK(JP): returning all classes for now.
    return set(class_count.keys())
    # return list of classes that are part of a Reward or LossOfLife rule