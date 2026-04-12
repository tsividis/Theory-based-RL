"""
carnival_decoder.py
----
Carnival RAM Reverse Engineering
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
from IPython import embed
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
# -----

# AGENT
AGENT_X = address_index(0x82)
DECODED_AGENT_Y = 203
# AGENT_STATUS = address_index(0xED) D1: if the address is static in 00 for more than 2 sates then we are frozne

AMMO = address_index(0x83)

# AGENT BULLET
AGENT_BULLET_Y = address_index(0xB7) # bottom of bb
AGENT_BULLET_X = address_index(0x84) # bottom of bb $ 0x84
AGENT_BULLET_DISPLAYED = address_index(0xD4) # bottom of bb 255 for bullet in screen
# AGENT_BULLET_AGE = address_index(0xCE) # bottom of bb

# AGENT BULLET
GHOST_X = address_index(0xEF)
GHOST_Y_REGION_1 = address_index(0xF5)
GHOST_Y_REGION_2 = address_index(0xF4)
GHOST_Y_REGION_3 = address_index(0xF3)
GHOST_Y_REGION_4 = address_index(0xF2)
GHOST_IN_SCREEN = address_index(0x81)
GHOST_SPRITE = address_index(0xF1)

# Offsets for positional values in RAM state.
# -----
X_OFFSET = -4
Y_OFFSET = 21

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 250 # NOTE(JP): This game has a different screen size. Whoah.

AGENT_WIDTH = 6
AGENT_HEIGHT = 13

AGENT_BULLET_WIDTH = 1
AGENT_BULLET_HEIGHT = 6

GHOST_WIDTH = 16
GHOST_HEIGHT = 15

# Object ids and class information
# -----

INITIAL_AGENT_ID = 2500
AGENT_CLASS_NAME = "500"

INITIAL_AGENT_BULLET_ID = 6000
AGENT_BULLET_CLASS_NAME = "600"

INITIAL_GHOST_ID = 8000
GHOST_CLASS_NAME = "800"

TOP_BOX_Y = 45
TOP_BOX_X = 72
TOP_BOX_WIDTH = 24
TOP_BOX_HEIGHT = 8
TOP_BOX_ID = 2000
TOP_BOX_CLASS = "2000"

WHEEL_Y = 31
WHEEL_X = 70
WHEEL_WIDTH = 28
WHEEL_HEIGHT = 12
WHEEL_BOX_ID = 3000
WHEEL_CLASS = "3000"

RIGHT_WHEEL_Y = 31
RIGHT_WHEEL_X = 70
RIGHT_WHEEL_WIDTH = 4
RIGHT_WHEEL_HEIGHT = 2
RIGHT_WHEEL_BOX_ID = 3001
WHEEL_CLASS = "3000"

LEFT_WHEEL_Y = 31
LEFT_WHEEL_X = 94
LEFT_WHEEL_WIDTH = 4
LEFT_WHEEL_HEIGHT = 2
LEFT_WHEEL_BOX_ID = 3002
WHEEL_CLASS = "3000"

#####################
#                   #
#      Decoder      #
#                   #
#####################

class CarnivalDecoder(Decoder):
    """Decoder for Carnival.

        Attributes:
            instances(dict): contains Objects that are updated each timestep.
            classes(list): list of tuples: (class_name, dynamic_type).
    """

    def __init__(self):
        super(CarnivalDecoder, self).__init__()
        self.instances = {}
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_agent_id = INITIAL_AGENT_ID
        self.next_agent_bullet_id = INITIAL_AGENT_BULLET_ID
        self.next_ghost_id = INITIAL_GHOST_ID

        # NOTE(JP): This section is used for objects that need to change ID each time
        # they disappear and reappear in the screen.
        self.next_agent_id_used = False
        self.next_agent_bullet_id_used = False
        self.x = -1
        self.bullet_age = 0
        self.c = 0
        self.ram_info = {}

    def decode_info(self, ram):
        """Complement info dict."""
        self.ram_info["ammo"] = ram[AMMO]

    def get_info(self, info):
        info.update(self.ram_info)
        return info

    def build_classes(self):
        """Build list of classess with a flag that identifies them as dynamic classes.
        """
        return [
            (AGENT_CLASS_NAME, True),
            (AGENT_BULLET_CLASS_NAME, True),
            (GHOST_CLASS_NAME, True),
            (TOP_BOX_CLASS, False),
            (WHEEL_CLASS, False),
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
        DECODED_AGENT_X = ram[AGENT_X]
        x = DECODED_AGENT_X + X_OFFSET
        y = DECODED_AGENT_Y - 1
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

        agent_bullet_displayed = ram[AGENT_BULLET_DISPLAYED] # True for alive, False for dead.
        if agent_bullet_displayed == 0:
            self.bullet_age = 0
            return {}

        if self.bullet_age == 0:
            self.next_agent_bullet_id += 1

        agent_bullet_id = self.next_agent_bullet_id
        self.bullet_age += 1
        x = ram[AGENT_BULLET_X] + X_OFFSET - 1
        y = ram[AGENT_BULLET_Y] + Y_OFFSET
        if ram[AGENT_BULLET_Y] < 100:
            y = y - 5

        bb = pygame.Rect(x, y, AGENT_BULLET_WIDTH, AGENT_BULLET_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        if agent_bullet_id in self.instances:
            self.instances[agent_bullet_id].update(bb, timestep)
        else:
            self.instances[agent_bullet_id] = Object(
                agent_bullet_id, AGENT_BULLET_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[agent_bullet_id].get_info_dict()

    def decode_ghost(self, ram, timestep):
        """Decode ghost.
        """
        if ram[GHOST_IN_SCREEN] == 79 or ram[GHOST_IN_SCREEN] == 0:
            return {}
        elif ram[GHOST_IN_SCREEN] == 1:
            self.next_ghost_id += 1
        else:
            pass

        ghost_id = self.next_ghost_id
        x = ram[GHOST_X] + X_OFFSET
        y = self.calc_ghost_y(ram, timestep)

        bb = pygame.Rect(x, y, GHOST_WIDTH, GHOST_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)

        if ghost_id in self.instances:
            self.instances[ghost_id].update(bb, timestep)
        else:
            self.instances[ghost_id] = Object(
                ghost_id, GHOST_CLASS_NAME, bb, timestep, screen_size)

        return self.instances[ghost_id].get_info_dict()

    def calc_ghost_y(self, ram, timestep):
        # NOTE(JP): the constant only changes on even number timesteps. Not intuitive.
        decoded_ghost_sprite = ram[GHOST_SPRITE]
        if timestep % 2 == 0:
            self.c = decoded_ghost_sprite

        region_1 = ram[GHOST_Y_REGION_1]
        region_2 = ram[GHOST_Y_REGION_2]
        region_3 = ram[GHOST_Y_REGION_3]
        region_4 = ram[GHOST_Y_REGION_4]

        if region_1 != 140:
            y = 161 + region_1 - (self.c + 14) - 35
        elif region_2 != 140:
            y = 167 + region_2 - self.c - 35
        elif region_3 != 140:
            y = 188 + region_3 - self.c - 35
        else:
            raise ValueError

        return y

    def decode_top_box(self, timestep):
        """
        """
        bb = pygame.Rect(TOP_BOX_X, TOP_BOX_Y, TOP_BOX_WIDTH, TOP_BOX_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)
        self.instances[TOP_BOX_ID] = Object(
            TOP_BOX_ID, TOP_BOX_CLASS, bb, timestep, screen_size)

        if TOP_BOX_ID in self.instances:
            self.instances[TOP_BOX_ID].update(bb, timestep)
        else:
            self.instances[TOP_BOX_ID] = Object(
                TOP_BOX_ID, TOP_BOX_CLASS, bb, timestep, screen_size)

        return self.instances[TOP_BOX_ID].get_info_dict()


    def decode_wheel(self, timestep):
        """
        """
        bb = pygame.Rect(WHEEL_X, WHEEL_Y, WHEEL_WIDTH, WHEEL_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)
        self.instances[WHEEL_BOX_ID] = Object(
            WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        if WHEEL_BOX_ID in self.instances:
            self.instances[WHEEL_BOX_ID].update(bb, timestep)
        else:
            self.instances[WHEEL_BOX_ID] = Object(
                WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        return self.instances[WHEEL_BOX_ID].get_info_dict()

    def decode_left_wheel(self, timestep):
        """
        """
        bb = pygame.Rect(LEFT_WHEEL_X, LEFT_WHEEL_Y, LEFT_WHEEL_WIDTH, LEFT_WHEEL_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)
        self.instances[LEFT_WHEEL_BOX_ID] = Object(
            LEFT_WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        if LEFT_WHEEL_BOX_ID in self.instances:
            self.instances[LEFT_WHEEL_BOX_ID].update(bb, timestep)
        else:
            self.instances[LEFT_WHEEL_BOX_ID] = Object(
                LEFT_WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        return self.instances[LEFT_WHEEL_BOX_ID].get_info_dict()

    def decode_right_wheel(self, timestep):
        """
        """
        bb = pygame.Rect(RIGHT_WHEEL_X, RIGHT_WHEEL_Y, RIGHT_WHEEL_WIDTH, RIGHT_WHEEL_HEIGHT)
        screen_size = (SCREEN_HEIGHT, SCREEN_WIDTH)
        self.instances[RIGHT_WHEEL_BOX_ID] = Object(
            RIGHT_WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        if RIGHT_WHEEL_BOX_ID in self.instances:
            self.instances[RIGHT_WHEEL_BOX_ID].update(bb, timestep)
        else:
            self.instances[RIGHT_WHEEL_BOX_ID] = Object(
                RIGHT_WHEEL_BOX_ID, WHEEL_CLASS, bb, timestep, screen_size)

        return self.instances[RIGHT_WHEEL_BOX_ID].get_info_dict()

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

        ghost = self.decode_ghost(ram, timestep)
        if ghost:
            instances[ghost["id"]] = ghost

        top_box = self.decode_top_box(timestep)
        if top_box:
            instances[top_box["id"]] = top_box

        wheel = self.decode_wheel(timestep)
        if wheel:
            instances[wheel["id"]] = wheel

        # left_wheel = self.decode_left_wheel(timestep)
        # if left_wheel:
        #     instances[left_wheel["id"]] = left_wheel

        # right_wheel = self.decode_right_wheel(timestep)
        # if right_wheel:
        #     instances[right_wheel["id"]] = right_wheel

        self.decode_info(ram)

        return instances