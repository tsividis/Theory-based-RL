"""
space_invaders_decoder.py
----
Space Invaders RAM Reverse Engineering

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

# Local
from decoders_atari.decoders.decoder import Decoder, address_index, step
from atari.trajectory.object import Object


#####################
#                   #
#     Constants     #
#                   #
#####################

# Memory address

# AGENT
AGENT_X = address_index(0x9C)
DECODED_AGENT_Y = 185  # bottom of bb
AGENT_STATUS = address_index(0xED)


# AGENT BULLET
AGENT_BULLET_Y = address_index(0xD5)  # bottom of bb
AGENT_BULLET_X = address_index(0xD7)
AGENT_BULLET_DISPLAYED = address_index(0xEE)  # bottom of bb
AGENT_BULLET_AGE = address_index(0xCE)  # bottom of bb

# ALIEN BULLET #1
ALIEN_BULLET_1_Y = address_index(0xD1)  # bottom of bb
ALIEN_BULLET_1_X = address_index(0xD3)

# ALIEN BULLET #2
ALIEN_BULLET_2_Y = address_index(0xD2)  # bottom of bb
ALIEN_BULLET_2_X = address_index(0xD4)
# AGENT_BULLET_DISPLAYED = address_index(0xEE)  # bottom of bb
# AGENT_BULLET_AGE = address_index(0xCE)  # bottom of bb

# ALIEN BULLET #2

# Offsets for positional values in RAM state.
X_OFFSET = -1
Y_OFFSET = 4

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210

AGENT_WIDTH = 8
AGENT_HEIGHT = 10

AGENT_BULLET_WIDTH = 1
AGENT_BULLET_HEIGHT = 8

ALIEN_BULLET_WIDTH = 1
ALIEN_BULLET_HEIGHT = 7

BOTTOM_WALL_WIDTH = 160
BOTTOM_WALL_HEIGHT = 15


# Instantiate objects
# -----
# BOTTOM_WALL_RECT = pygame.Rect(0, 194, BOTTOM_WALL_WIDTH, BOTTOM_WALL_HEIGHT)


# Object ids and class information
# -----

INITIAL_AGENT_ID = 10000
AGENT_CLASS_NAME = "500"

DEAD_AGENT_ID = -777
DEAD_AGENT_CLASS = "-777"

INITIAL_AGENT_BULLET_ID = 3000
AGENT_BULLET_CLASS_NAME = "600"

INITIAL_ALIEN_BULLET_ID = 7000
ALIEN_BULLET_CLASS_NAME = "700"


#####################
#                   #
#      Decoder      #
#                   #
#####################


class SpaceInvadersDecoder(Decoder):
    """Decoder for Space Invaders.

    Attributes:
        instances(dict): contains Objects that are updated each timestep.
        classes(list): list of tuples: (class_name, dynamic_type).
    """

    def __init__(self):
        super(SpaceInvadersDecoder, self).__init__()
        self.instances = {}
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.timesteps_dead = 0
        self.next_agent_id = INITIAL_AGENT_ID
        self.next_agent_bullet_id = INITIAL_AGENT_BULLET_ID
        self.next_alien_bullet_id = INITIAL_ALIEN_BULLET_ID


        # NOTE(JP): This section is used for objects that need to change ID each time
        # they disappear and reappear in the screen.
        self.next_agent_id_used = False
        self.next_agent_bullet_id_used = False
        self.next_alien_bullet_1_id_used = False
        self.x = 0

        self.old_y_1 = 300
        self.old_y_2 = 300
        self.old_alien_bullet_id = INITIAL_AGENT_BULLET_ID
        self.new_alien_bullet_id = INITIAL_AGENT_BULLET_ID + 1

    def build_classes(self):
        """Build list of classess with a flag that identifies them as dynamic classes."""
        return [
            (AGENT_CLASS_NAME, True),
            (AGENT_BULLET_CLASS_NAME, True),
            (ALIEN_BULLET_CLASS_NAME, True),
        ]

    def decode_agent(self, ram, timestep):
        """Decode the agent object from the RAM state.

        Args:
            ram (ndarray): the ram state.
            timestep (int): state timestep (TODO: which timestep?).

        Returns:
           dict: contains the agent's object information for a single timestep.
        """

        def get_agent_id_class(agent_is_dead):
            if agent_is_dead and self.timesteps_dead > 5:
                return DEAD_AGENT_ID, DEAD_AGENT_CLASS
            elif not agent_is_dead and self.timesteps_dead > 5:
                self.next_agent_id += 1
                return self.next_agent_id, AGENT_CLASS_NAME
            else:
                return self.next_agent_id, AGENT_CLASS_NAME

        agent_is_dead = ram[AGENT_STATUS]

        # Increment ID if agent is dead
        if agent_is_dead:
            self.timesteps_dead += 1
        else:
            self.timesteps_dead = 0

        agent_id, agent_class = get_agent_id_class(agent_is_dead)

        x = ram[AGENT_X] + X_OFFSET
        y = DECODED_AGENT_Y

        # BB
        bb = pygame.Rect(x, y, AGENT_WIDTH, AGENT_HEIGHT)

        if agent_id in self.instances:
            self.instances[agent_id].update(bb, timestep)
        else:
            self.instances[agent_id] = Object(agent_id, agent_class, bb, timestep)

        return self.instances[agent_id].get_info_dict()

    def decode_agent_bullet(self, ram, timestep):
        """Decode the agent object from the RAM state.

        Args:
            ram (ndarray): the ram state.
            timestep (int): state timestep (TODO: which timestep?).

        Returns:
           dict: contains the agent's object information for a single timestep.
        """
        # Status
        # agent_bullet_displayed = ram[AGENT_BULLET_DISPLAYED] # True for alive, False for dead.
        agent_bullet_age = ram[AGENT_BULLET_AGE]  # True for alive, False for dead.

        # Position
        if agent_bullet_age == 0:
            return {}
        elif agent_bullet_age == 1:
            self.next_agent_bullet_id += 1

        agent_bullet_id = self.next_agent_bullet_id

        y = 2 * ram[AGENT_BULLET_Y] + Y_OFFSET
        x = ram[AGENT_BULLET_X] + X_OFFSET - 1

        # BB
        bb = pygame.Rect(x, y, AGENT_BULLET_WIDTH, AGENT_BULLET_HEIGHT)

        if agent_bullet_id in self.instances:
            self.instances[agent_bullet_id].update(bb, timestep)
        else:
            self.instances[agent_bullet_id] = Object(
                agent_bullet_id, AGENT_BULLET_CLASS_NAME, bb, timestep
            )

        return self.instances[agent_bullet_id].get_info_dict()

    def decode_alien_bullets(self, ram, timestep):
        """Decode the agent object from the RAM state.

        Args:
            ram (ndarray): the ram state.
            timestep (int): state timestep (TODO: which timestep?).

        Returns:
           dict: contains the agent's object information for a single timestep.
        """

        y_1 = 2 * ram[ALIEN_BULLET_1_Y] + Y_OFFSET
        x_1 = ram[ALIEN_BULLET_1_X] + X_OFFSET - 1
        bb_new_bullet = pygame.Rect(x_1, y_1, ALIEN_BULLET_WIDTH, ALIEN_BULLET_HEIGHT)

        y_2 = 2 * ram[ALIEN_BULLET_2_Y] + Y_OFFSET
        x_2 = ram[ALIEN_BULLET_2_X] + X_OFFSET - 1
        bb_old_bullet = pygame.Rect(x_2, y_2, ALIEN_BULLET_WIDTH, ALIEN_BULLET_HEIGHT)

        # change
        if y_2 < self.old_y_2 or y_1 < self.old_y_1:
            self.old_alien_bullet_id = self.new_alien_bullet_id
            self.next_alien_bullet_id += 1
            self.new_alien_bullet_id = self.next_alien_bullet_id
        self.old_y_2 = y_2
        self.old_y_1 = y_1

        # new
        new_bullet = Object(
            self.new_alien_bullet_id, ALIEN_BULLET_CLASS_NAME, bb_new_bullet, timestep
        )

        if self.new_alien_bullet_id in self.instances:
            self.instances[self.new_alien_bullet_id].update(bb_new_bullet, timestep)
        else:
            self.instances[self.new_alien_bullet_id] = new_bullet

        # old
        old_bullet = Object(
            self.old_alien_bullet_id, ALIEN_BULLET_CLASS_NAME, bb_old_bullet, timestep
        )

        if self.old_alien_bullet_id in self.instances:
            self.instances[self.old_alien_bullet_id].update(bb_old_bullet, timestep)
        else:
            self.instances[self.old_alien_bullet_id] = old_bullet

        return [
            self.instances[self.old_alien_bullet_id].get_info_dict(),
            self.instances[self.new_alien_bullet_id].get_info_dict(),
        ]

    def decode(self, ram, timestep):
        """Orchestrate the decoding relevant objects.

        Relevant objects:
            - Agent:
            - Agent bullet:
            - Alien bullets:
        """
        instances = {}

        agent = self.decode_agent(ram, timestep)
        if agent:
            instances[agent["id"]] = agent

        agent_bullet = self.decode_agent_bullet(ram, timestep)
        if agent_bullet:
            instances[agent_bullet["id"]] = agent_bullet

        alien_bullets = self.decode_alien_bullets(ram, timestep)
        for alien_bullet in alien_bullets:
            if alien_bullet:
                instances[alien_bullet["id"]] = alien_bullet

        return instances