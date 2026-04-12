"""
freeway_decoder.py
----
Freeway RAM Reverse Engineering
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
AGENT_X = 45  #Always going to be the same, agent only moves vertically
DECODED_AGENT_Y = address_index(0x8e) # bottom of bb
# AGENT_STATUS = address_index(0xED)

# Offsets for positional values in RAM state.
# -----
X_OFFSET = -1 #Not needed as agent only moves in Y state
Y_OFFSET = - 17

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210

AGENT_WIDTH = 6
AGENT_HEIGHT = 8

# Object ids and class information
# -----

INITIAL_AGENT_ID = 500
AGENT_CLASS_NAME = "500"

LOGO_Y = 197
LOGO_X = 20
LOGO_WIDTH = 36
LOGO_HEIGHT = 6
LOGO_BOX_ID = 3000
LOGO_CLASS = "3000"

#####################
#                   #
#      Decoder      #
#                   #
#####################

class FreewayDecoder(Decoder):
    """Decoder for Demon Attack.

        Attributes:
            instances(dict): contains Objects that are updated each timestep.
            classes(list): list of tuples: (class_name, dynamic_type).
    """

    def __init__(self):
        super(FreewayDecoder, self).__init__()
        self.instances = {}
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_agent_id = INITIAL_AGENT_ID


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
        agent_id = self.next_agent_id

        # Decode X Value
        x = AGENT_X + X_OFFSET
        y = SCREEN_HEIGHT - ram[DECODED_AGENT_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, AGENT_WIDTH, AGENT_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        # Update the agent's ID when it scores
        # if ram[DECODED_AGENT_Y] > 176:
        #     self.next_agent_id = self.next_agent_id + 1
        # agent_id = self.next_agent_id

        # Create object or update existing object
        if agent_id in self.instances:
            self.instances[agent_id].update(bb, timestep)
        else:
            self.instances[agent_id] = Object(
                agent_id, AGENT_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[agent_id].get_info_dict()


    def decode_logo(self, timestep):
        """
        """
        bb = pygame.Rect(LOGO_X, LOGO_Y, LOGO_WIDTH, LOGO_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)
        self.instances[LOGO_BOX_ID] = Object(
            LOGO_BOX_ID, LOGO_CLASS, bb, timestep, screen_size)

        if LOGO_BOX_ID in self.instances:
            self.instances[LOGO_BOX_ID].update(bb, timestep)
        else:
            self.instances[LOGO_BOX_ID] = Object(
                LOGO_BOX_ID, LOGO_CLASS, bb, timestep, screen_size)

        return self.instances[LOGO_BOX_ID].get_info_dict()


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

        logo = self.decode_logo(timestep)
        if logo: instances[logo["id"]] = logo

        return instances