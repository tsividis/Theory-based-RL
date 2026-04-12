"""
demon_attack_decoder.py
----
Demon Attack RAM Reverse Engineering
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
AGENT_X = address_index(0x90)
DECODED_AGENT_Y = 175 # bottom of bb
# AGENT_STATUS = address_index(0xED)

# AGENT BULLET
AGENT_BULLET_Y = address_index(0x95) # bottom of bb
AGENT_BULLET_X = address_index(0x96) # bottom of bb

# AGENT_BULLET_DISPLAYED = address_index(0xEE) # bottom of bb
# AGENT_BULLET_AGE = address_index(0xCE) # bottom of bb


# Offsets for positional values in RAM state.
# -----
X_OFFSET = 93
Y_OFFSET = 32 #Not needed as agent only moves in X state

X_DIRECTORY = [33,17,241,225,209,177,145,129,
            98,82,50,34,18,2,242,226,210,194,178,162,146,130,
            99,83,67,51,19,3,243,195,163,147,
            100,84,68,52,20,4,244,228,196,180,164,148,132,
            101,85,69,37,21,245,213,197,181,165,133,
            102,86,54,38,6,214,182,166,150,134,
            103,87,71,39,23,247,199,183,151,
            104,88,56,40,8,248,216,72
            ]

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210 #

AGENT_WIDTH = 7
AGENT_HEIGHT = 12

AGENT_BULLET_WIDTH = 1
AGENT_BULLET_HEIGHT = 9



# Object ids and class information
# -----

INITIAL_AGENT_ID = 500
AGENT_CLASS_NAME = "500"

INITIAL_AGENT_BULLET_ID = 600
AGENT_BULLET_CLASS_NAME = "600"


#####################
#                   #
#      Decoder      #
#                   #
#####################

class DemonAttackDecoder(Decoder):
    """Decoder for Demon Attack.

        Attributes:
            instances(dict): contains Objects that are updated each timestep.
            classes(list): list of tuples: (class_name, dynamic_type).
    """

    def __init__(self):
        super(DemonAttackDecoder, self).__init__()
        self.instances = {}
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_agent_id = INITIAL_AGENT_ID
        self.next_agent_bullet_id = INITIAL_AGENT_BULLET_ID

        # NOTE(JP): This section is used for objects that need to change ID each time
        # they disappear and reappear in the screen.
        self.next_agent_id_used = False
        self.next_agent_bullet_id_used = False
        self.x = -1

    def build_classes(self):
        """Build list of classess with a flag that identifies them as dynamic classes.
        """
        return [
            (AGENT_CLASS_NAME, True),
            (AGENT_BULLET_CLASS_NAME, True),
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
        value = ram[AGENT_X]
        bits = format(value, '08b')
        loop_number = bits[4:8]
        loop_position = bits[0:4]
        logging.info("Loop number and position")
        logging.info(loop_number)
        logging.info(loop_position)


        DECODED_AGENT_X = ram[AGENT_X]
        x = 80- (int(loop_position,2) + int(loop_number,2))
        logging.info(int(loop_position,2) + int(loop_number,2))

        # x = X_DIRECTORY.index(DECODED_AGENT_X)
        # logging.info(x)

        y = DECODED_AGENT_Y
        bb = pygame.Rect(x, y, AGENT_WIDTH, AGENT_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        # Create object or update existing object
        if agent_id in self.instances:
            self.instances[agent_id].update(bb, timestep)
        else:
            self.instances[agent_id] = Object(
                agent_id, AGENT_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[agent_id].get_info_dict()

    def decode_agent_bullet(self, ram, timestep):
        """Decode the agent object from the RAM state.

        Args:
            ram (ndarray): the ram state.
            timestep (int): state timestep (TODO: which timestep?).

        Returns:
           dict: contains the agent's object information for a single timestep.
        """
        agent_bullet_id = self.next_agent_bullet_id
        value = ram[AGENT_BULLET_X]
        bits = format(value, '08b')
        loop_number = bits[4:8]
        loop_position = bits[0:4]


        x = (int(loop_number,2) ) * (-1) - int(loop_position,2) + X_OFFSET +18 # use the position from the agent
        y = 210-ram[AGENT_BULLET_Y] - Y_OFFSET
        bb = pygame.Rect(x, y, AGENT_BULLET_WIDTH, AGENT_BULLET_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        # NOTE(JP): used for SI
        # agent_bullet_displayed = ram[AGENT_BULLET_DISPLAYED] # True for alive, False for dead.
        # agent_bullet_age = ram[AGENT_BULLET_AGE] # True for alive, False for dead.
        # if agent_bullet_age <= 1:
        #     self.x = ram[AGENT_X] + X_OFFSET + (AGENT_WIDTH / 2) + 1 # TODO(JP): change the way we keep the value of x stored.
        # if agent_bullet_age == 0:
        #     return {}


        if ram[AGENT_BULLET_Y] <= 3:
            return {}

        if agent_bullet_id in self.instances:
            self.instances[agent_bullet_id].update(bb, timestep)
        else:
            self.instances[agent_bullet_id] = Object(
                agent_bullet_id, AGENT_BULLET_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[agent_bullet_id].get_info_dict()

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

        agent_bullet = self.decode_agent_bullet(ram, timestep)
        if agent_bullet: instances[agent_bullet["id"]] = agent_bullet

        return instances