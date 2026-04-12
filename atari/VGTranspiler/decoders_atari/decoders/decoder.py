"""
decoder.py
---
An abstract class for game decoders.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from abc import ABCMeta, abstractmethod
from typing import Counter


#####################
#                   #
#    ABCDecoder     #
#                   #
#####################

class Decoder(object):
    """Abstract class for any RAM decoder.
    """

    __metaclass__ = ABCMeta

    @abstractmethod
    def __init__(self):
        self.instances = {}
        # TODO(JP): If this was a dict it would be less confusing.
        self.classes = [] # contains tuples of the form: (class_name, class_moves)

    @abstractmethod
    def decode(self, ram, size, timestep):
        """This method should take in a ram state and return a state in a possible state
        action history. Also has access to the atari (ALE) object for further access of
        property values.
        """
        pass

    @abstractmethod
    def build_classes(self):
        """This method should initialize the list of classes for each game.
        """
        pass

    def get_sprite_cache(self, decoded_instances):
        sprite_cache = {}
        for instance_id in decoded_instances:
            sprite_hash = decoded_instances[instance_id]['sprite_hash']
            sprite = decoded_instances[instance_id]['sprite_within_bounding_box']
            if sprite_hash not in sprite_cache:
                sprite_cache[sprite_hash] = sprite
            decoded_instances[instance_id].pop('sprite_within_bounding_box')
        return decoded_instances, sprite_cache

    def get_class_descriptions(self):
        """Build dict that contains class descriptions.
        """
        class_descriptions = {}
        for class_name, moves in self.classes:
            class_descriptions[class_name] = create_class_description(moves)
        return class_descriptions

    def get_info(self, info):
        """Default method that returns unchanged info."""
        return info

######################
#                    #
#  Helper functions  #
#                    #
######################

def address_index(address):
    return address - 128


def create_class_description(moves):
    return {
        "cooldown_counter": Counter([0]),
        "cooldown_params": set([0]),
        "moves": moves,
        "perc_class_presence_in_game": 1.0,
        "shape_name": "rect"
    }


def step(instances, reward, done, lives, action, timestep, num_episode, size):

    return {
        "timestep": timestep,
        "num_episode": num_episode,
        "objects": instances,
        "lives": lives,
        "action": action,
        "reward": reward,
        "done": done,
        "height": size[0],
        "width": size[1],
    }


def linear_map(from_low, from_high, to_low, to_high, x):
    """Map value of x from scale [from_low, from_high] to [to_low, to_high].
    """
    return (x - from_low) * (to_high - to_low) / (from_high - from_low) + to_low
