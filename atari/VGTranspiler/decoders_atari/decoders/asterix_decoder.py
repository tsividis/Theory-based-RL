"""
asterix_decoder.py
----
Asterix RAM Reverse Engineering
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from os import times
from typing import Counter

# Third party
import pygame
from absl import logging
# Local
from decoders_atari.decoders.decoder import Decoder, address_index, step
from atari.trajectory.object import Object


#####################
#                   #
#     Constants     #
#                   #
#####################

# Memory address
# -----

# AGENT
AGENT_X = address_index(0xa9)
DECODED_AGENT_Y = address_index(0xa8) # bottom of bb
AGENT_STATUS = address_index(0xc5) # Value will be 1 if agent is death, 0 otherwise

# Offsets for positional values in RAM state.
# -----
X_OFFSET = 0
Y_OFFSET = -59 #Not needed as agent only moves in X state

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210 #

AGENT_WIDTH = 9
AGENT_HEIGHT = 11

# Object ids and class information
# -----

INITIAL_AGENT_ID = 500
AGENT_CLASS_NAME = "500"

#####################
#                   #
#      Decoder      #
#                   #
#####################

class AsterixDecoder(Decoder):
    """Decoder for Demon Attack.

        Attributes:
            instances(dict): contains Objects that are updated each timestep.
            classes(list): list of tuples: (class_name, dynamic_type).
    """

    def __init__(self):
        super(AsterixDecoder, self).__init__()
        self.instances = {}
        self.classes = self.build_classes()

        self.next_agent_id = INITIAL_AGENT_ID
        self.next_agent_bullet_id = INITIAL_AGENT_BULLET_ID
        self.is_agent_alive = True

        # NOTE(JP): This section is used for objects that need to change ID each time
        # they disappear and reappear in the screen.
        self.next_agent_id_used = False


    def build_classes(self):
        """Build list of classess with a flag that identifies them as dynamic classes.
        """
        return [
            (AGENT_CLASS_NAME, True),
        ]

    def decode_agent(self, ram, timestep):
        """Decode the agent object from the RAM state.

        Args:
            ram (ndarray): the ram state.
            timestep (int): state timestep (TODO: which timestep?).

        Returns:
           dict: contains the agent's object information for a single timestep.
        """
        #If agent is death, change Agent ID so we can identify a new spawned agent once it reappears
        if ram[AGENT_STATUS] == 1:
            self.next_agent_id +=1
            self.is_agent_alive = False
            return {}

        self.is_agent_alive = True
        agent_id = self.next_agent_id

        DECODED_AGENT_X = ram[AGENT_X]
        x = DECODED_AGENT_X
        y = SCREEN_HEIGHT - ram[DECODED_AGENT_Y] + Y_OFFSET

        bb = pygame.Rect(x, y, AGENT_WIDTH, AGENT_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        # Create object or update existing object
        if agent_id in self.instances:
            self.instances[agent_id].update(bb, timestep)
        else:
            self.instances[agent_id] = Object(
                agent_id, AGENT_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[agent_id].get_info_dict()

    def decode(self, ram, timestep):
        """Orchestrate the decoding relevant objects.

        Relevant objects:
            - Agent:
            - Agent bullet:
            - Alien bullets:
        """
        instances = {}

        agent = self.decode_agent(ram, timestep)
        if agent: instances[agent["id"]] = agent

        return instances