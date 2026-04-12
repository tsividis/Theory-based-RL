"""
pacman_decoder.py
----
Pacman RAM Reverse Engineering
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

AGENT_X = address_index(0x8A)
AGENT_Y = address_index(0x90)

ORANGE_X = address_index(0x86)
ORANGE_Y = address_index(0x8C)

BLUE_X = address_index(0x87)
BLUE_Y = address_index(0x8D)

PINK_X = address_index(0x88)
PINK_Y = address_index(0x8E)

RED_X = address_index(0x89)
RED_Y = address_index(0x8F)


# Offsets for positional values in RAM state.
X_OFFSET = -12
Y_OFFSET = 1

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210

AGENT_WIDTH = 8
AGENT_HEIGHT = 10

GHOST_WIDTH = 8
GHOST_HEIGHT = 10


# Instantiate objects
# -----
Y_WALL_OFFSET = 35
THIN_WIDTH = 4
RECT_WALL_WIDTH = 28
SMALLER_RECT_WALL_WIDTH = 20
INITIAL_WALL_ID = 5000

"""
Each object:
    (x, y, w, h, class_name)
"""

_WALLS = [
    # FIRST ROW
    (0, 36 - Y_WALL_OFFSET, THIN_WIDTH, 36, "2500"),
    (40, 36 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    (116, 36 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    (156, 36 - Y_WALL_OFFSET, THIN_WIDTH, 36, "2500"),

    # SECOND ROW
    (24, 72 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    (132, 72 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),

    # SECOND PT2 ROW
    (24, 96 - Y_WALL_OFFSET, RECT_WALL_WIDTH, 12, "2502"),
    (108, 96 - Y_WALL_OFFSET, RECT_WALL_WIDTH, 12, "2502"),

    (0, 72 - Y_WALL_OFFSET, 12, 12, "2505"),
    (148, 72 - Y_WALL_OFFSET, 12, 12, "2505"),

    # THIRD ROW
    (0, 96 - Y_WALL_OFFSET, 12, 12, "2505"),
    (0, 120 - Y_WALL_OFFSET, 12, 12, "2505"),

    (8, 108 - Y_WALL_OFFSET, THIN_WIDTH, 12, "2507"),
    (148, 108 - Y_WALL_OFFSET, THIN_WIDTH, 12, "2507"),

    # (132, 96 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    (148, 96 - Y_WALL_OFFSET, 12, 12, "2505"),
    (148, 120 - Y_WALL_OFFSET, 12, 12, "2505"),


    # FOURTH PT1 ROW
    (24, 120 - Y_WALL_OFFSET, RECT_WALL_WIDTH, 12, "2502"),
    (108, 120 - Y_WALL_OFFSET, RECT_WALL_WIDTH, 12, "2502"),
    # FOURTH PT1 ROW
    (24, 132 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    (132, 132 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),


    # LAST MIDDLE ROW
    (40, 144 - Y_WALL_OFFSET, THIN_WIDTH, 36, "2500"),
    (116, 144 - Y_WALL_OFFSET, THIN_WIDTH, 36, "2500"),
    #rects
    (40, 180 - Y_WALL_OFFSET, SMALLER_RECT_WALL_WIDTH, 12, "2502"),
    (100, 180 - Y_WALL_OFFSET, SMALLER_RECT_WALL_WIDTH, 12, "2502"),
    # (116, 156 - Y_WALL_OFFSET, THIN_WIDTH, 24, "2501"),
    # (156, 156 - Y_WALL_OFFSET, THIN_WIDTH, 36, "2500"),

    # LAST MIDDLE ROW
    #rects
    (0, 144 - Y_WALL_OFFSET, 12, 12, "2502"),
    (148, 144 - Y_WALL_OFFSET, 12, 12, "2502"),

    (0, 156 - Y_WALL_OFFSET, THIN_WIDTH, 50, "2506"),
    (156, 156 - Y_WALL_OFFSET, THIN_WIDTH, 50, "2506"),

]

# Object ids and class information
# -----
INITIAL_AGENT_ID = 501
AGENT_CLASS_NAME = "500"

INITIAL_ORANGE_ID = 601
INITIAL_BLUE_ID = 602
INITIAL_PINK_ID = 603
INITIAL_RED_ID = 604
GHOST_CLASS_NAME = "300"

# OTHER BOX objects
CENTER_WIDTH = 32
CENTER_HEIGHT = 36
CENTER_CLASS_NAME = "700"


#####################
#                   #
#      Decoder      #
#                   #
#####################

class MsPacmanDecoder(Decoder):
    """Decoder for MsPacman.
    """

    def __init__(self):
        super(MsPacmanDecoder, self).__init__()
        self.instances = {}
        # self.brick_grid = build_bricks_to_address()
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_agent_id = INITIAL_AGENT_ID
        self.next_orange_id = INITIAL_ORANGE_ID
        self.next_blue_id = INITIAL_BLUE_ID
        self.next_pink_id = INITIAL_PINK_ID
        self.next_red_id = INITIAL_RED_ID


    def build_classes(self):
        return [
            (AGENT_CLASS_NAME, True),
            (GHOST_CLASS_NAME, True),
        ]

    def decode_agent(self, ram, timestep):
        idx = self.next_agent_id
        x = ram[AGENT_X] + X_OFFSET
        y = ram[AGENT_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, AGENT_WIDTH, AGENT_HEIGHT)

        if idx in self.instances:
            self.instances[idx].update(bb, timestep)
        else:
            self.instances[idx] = Object(
                idx, AGENT_CLASS_NAME, bb, timestep)

        return self.instances[idx].get_info_dict()

    def decode_orange(self, ram, timestep):
        idx = self.next_orange_id
        x = ram[ORANGE_X] + X_OFFSET
        y = ram[ORANGE_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, GHOST_WIDTH, GHOST_HEIGHT)

        if idx in self.instances:
            self.instances[idx].update(bb, timestep)
        else:
            self.instances[idx] = Object(
                idx, GHOST_CLASS_NAME, bb, timestep)

        return self.instances[idx].get_info_dict()

    def decode_blue(self, ram, timestep):
        idx = self.next_blue_id
        x = ram[BLUE_X] + X_OFFSET
        y = ram[BLUE_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, GHOST_WIDTH, GHOST_HEIGHT)

        if idx in self.instances:
            self.instances[idx].update(bb, timestep)
        else:
            self.instances[idx] = Object(
                idx, GHOST_CLASS_NAME, bb, timestep)

        return self.instances[idx].get_info_dict()

    def decode_pink(self, ram, timestep):
        idx = self.next_pink_id
        x = ram[PINK_X] + X_OFFSET
        y = ram[PINK_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, GHOST_WIDTH, GHOST_HEIGHT)

        if idx in self.instances:
            self.instances[idx].update(bb, timestep)
        else:
            self.instances[idx] = Object(
                idx, GHOST_CLASS_NAME, bb, timestep)

        return self.instances[idx].get_info_dict()

    def decode_red(self, ram, timestep):
        idx = self.next_red_id
        x = ram[RED_X] + X_OFFSET
        y = ram[RED_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, GHOST_WIDTH, GHOST_HEIGHT)

        if idx in self.instances:
            self.instances[idx].update(bb, timestep)
        else:
            self.instances[idx] = Object(
                idx, GHOST_CLASS_NAME, bb, timestep)

        return self.instances[idx].get_info_dict()

    def decode_walls(self, ram, timestep):
        walls = {}
        walls_objects = []

        for index, w in enumerate(_WALLS):
            walls_objects.append(
                Object(
                    INITIAL_WALL_ID + index,
                    w[4],
                    pygame.Rect(w[0], w[1], w[2], w[3]),
                    timestep
                )
            )

        for wall in walls_objects:
            walls[wall.id] = wall.get_info_dict()
            self.instances[wall.id] = wall

        return walls

    def decode(self, ram, timestep):
        """Orchestrate the decoding of agent and ghosts.
        """
        instances = {}

        agent = self.decode_agent(ram, timestep)
        if agent: instances[agent["id"]] = agent

        orange = self.decode_orange(ram, timestep)
        if orange: instances[orange["id"]] = orange

        blue = self.decode_blue(ram, timestep)
        if blue: instances[blue["id"]] = blue

        pink = self.decode_pink(ram, timestep)
        if pink: instances[pink["id"]] = pink

        red = self.decode_red(ram, timestep)
        if red: instances[red["id"]] = red

        walls = self.decode_walls(ram, timestep)
        for wall in walls.values():
            instances[wall["id"]] = wall

        return instances
