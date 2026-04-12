"""
breakout_decoder.py
----
Breakout RAM Reverse Engineering

About memory address mappings:
    E3 --> X Position Ball (39 to C7, left wall to right)
    E5 --> Y Position Ball (18 to BB, top wall to off screen)
    E7 --> VX Ball
    E9 --> VY Ball
    C6 --> Paddle X (B4 left wall to 33 right wall)

    8C short brick mask
    8B big brick mask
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
BALL_X = address_index(0xE3)
BALL_Y = address_index(0xE5)

PADDLE_X = address_index(0xC8)
DECODED_PADDLE_Y = 189

# RAM state has a 25 pixel padding on the top.
TOP_PADDING = 25

# Offsets for positional values in RAM state.
X_OFFSET = -47
Y_OFFSET = 9

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210

BALL_WIDTH = 2
BALL_HEIGHT = 4

PADDLE_WIDTH = 16
PADDLE_HEIGHT = 4

TOP_WALL_WIDTH = 160
TOP_WALL_HEIGHT = 15

SIDE_WALL_WIDTH = 8
SIDE_WALL_HEIGHT = 157

BRICKS_PER_LAYER = 18
NUM_LAYERS = 6
BRICK_TOTAL_WIDTH = 144
BRICK_WIDTH = BRICK_TOTAL_WIDTH / BRICKS_PER_LAYER
BRICK_HEIGHT = 6

# Instantiate objects
# -----
TOP_WALL_RECT = pygame.Rect(0, 17, TOP_WALL_WIDTH, TOP_WALL_HEIGHT)
LEFT_WALL_RECT = pygame.Rect(0, 32, SIDE_WALL_WIDTH, SIDE_WALL_HEIGHT)
RIGHT_WALL_RECT = pygame.Rect(152, 32, SIDE_WALL_WIDTH, SIDE_WALL_HEIGHT)
LEFT_BOTTOM_BOX = pygame.Rect(0, 32 + SIDE_WALL_HEIGHT, 8, 7)
RIGHT_BOTTOM_BOX = pygame.Rect(152, 32 + SIDE_WALL_HEIGHT, 8, 7)

# Object ids and class information
# -----
INITIAL_PADDLE_ID = 500
PADDLE_CLASS_NAME = "500"

INITIAL_BALL_ID = 600
BALL_CLASS_NAME = "600"

INITIAL_BRICK_ID = 1000
BRICK_CLASS_NAME = "0"

INITIAL_WALL_ID = 2000
WALL_CLASS_NAME = "504"
BOTTOM_BOX_CLASS_NAME = "505"

INITIAL_TOP_WALL_ID = 2010
TOP_WALL_CLASS_NAME = "506"


#####################
#                   #
#      Decoder      #
#                   #
#####################

class BreakoutDecoder(Decoder):
    """Decoder for breakout.
    """

    def __init__(self):
        super(BreakoutDecoder, self).__init__()
        self.instances = {}
        self.brick_grid = build_bricks_to_address()
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_paddle_id = INITIAL_PADDLE_ID
        self.next_ball_id = INITIAL_BALL_ID
        self.next_brick_id = INITIAL_BRICK_ID
        self.next_ball_id_used = False

    def build_classes(self):
        return [
            (PADDLE_CLASS_NAME, True),
            (BALL_CLASS_NAME, True),
            (BRICK_CLASS_NAME, False),
            # NOTE(JP): Things were working before these 2 classes were included.
            (WALL_CLASS_NAME, False),
            (TOP_WALL_CLASS_NAME, False),
        ]

    def decode_paddle(self, ram, timestep):
        paddle_id = self.next_paddle_id
        x = ram[PADDLE_X] + X_OFFSET
        y = DECODED_PADDLE_Y
        bb = pygame.Rect(x, y, PADDLE_WIDTH, PADDLE_HEIGHT)

        if paddle_id in self.instances:
            self.instances[paddle_id].update(bb, timestep)
        else:
            self.instances[paddle_id] = Object(
                paddle_id, PADDLE_CLASS_NAME, bb, timestep)

        return self.instances[paddle_id].get_info_dict()

    def decode_ball(self, ram, timestep):
        """
        TODO(JP): Having the same ball id for all instances will be problematic.
        """
        # NOTE(JP): Ball presence in screen is codified in memory address that contains
        # Y-axis information.
        if ram[BALL_Y] == 0:
            if self.next_ball_id_used:
                self.next_ball_id_used = False
                self.next_ball_id += 1
            return {}

        self.next_ball_id_used = True

        # NOTE(JP): account (-2) for ball shape difference in X-axis. In ALE ball
        # is a square (4x4) in openai gym the ball is a rectangle (2x4).
        x = ram[BALL_X] + X_OFFSET - 2
        y = ram[BALL_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, BALL_WIDTH, BALL_HEIGHT)
        ball_id = self.next_ball_id

        if self.next_ball_id in self.instances:
            self.instances[ball_id].update(bb, timestep)
        else:
            self.instances[ball_id] = Object(ball_id, BALL_CLASS_NAME, bb, timestep)

        return self.instances[ball_id].get_info_dict()

    def decode_bricks(self, ram, timestep):
        """Iterate and decode bricks that are present in brick grid.
        """
        brick_count = 0
        bricks = {}

        for index, brick_coordinate in enumerate(self.brick_grid.keys()):
            y, x = brick_coordinate
            decoded_brick = self.decode_brick(ram, brick_coordinate, timestep)
            if decoded_brick:
                bricks[decoded_brick["id"]] = decoded_brick

        return bricks

    def decode_brick(self, ram, brick_coordinate, timestep):
        # Get the value from the RAM.
        r, c = brick_coordinate
        address, bit_index = self.brick_grid[brick_coordinate]
        value = ram[address_index(address)]

        # Check if brick's mask is present.
        bits = format(value, '08b')
        brick_is_present = bits[bit_index:bit_index+2]
        brick_is_present = all(x == '1' for x in brick_is_present)

        if brick_is_present:
            r, c = brick_coordinate
            x = c * BRICK_WIDTH + LEFT_WALL_RECT.right
            y = (NUM_LAYERS - r - 1) * BRICK_HEIGHT + TOP_WALL_RECT.bottom + TOP_PADDING
            brick_id = self.next_brick_id + y * 13 + x * 17
            bb = pygame.Rect(x, y, BRICK_WIDTH, BRICK_HEIGHT)

            if brick_id in self.instances:
                self.instances[brick_id].update(bb, timestep)
            else:
                self.instances[brick_id] = Object(
                    brick_id, BRICK_CLASS_NAME + str(r), bb, timestep)

            return self.instances[brick_id].get_info_dict()

        return None

    def decode_walls(self, ram, timestep):
        walls = {}
        walls_objects = [
            Object(INITIAL_WALL_ID + 1, WALL_CLASS_NAME, LEFT_WALL_RECT, timestep),
            Object(INITIAL_WALL_ID + 2, WALL_CLASS_NAME, RIGHT_WALL_RECT, timestep),
            Object(INITIAL_TOP_WALL_ID, TOP_WALL_CLASS_NAME, TOP_WALL_RECT, timestep),
            Object(INITIAL_WALL_ID + 3, BOTTOM_BOX_CLASS_NAME, LEFT_BOTTOM_BOX, timestep),
            Object(INITIAL_WALL_ID + 4, BOTTOM_BOX_CLASS_NAME, RIGHT_BOTTOM_BOX, timestep),
        ]

        for wall in walls_objects:
            walls[wall.id] = wall.get_info_dict()
            self.instances[wall.id] = wall

        return walls

    def decode(self, ram, timestep):
        """Orchestrate the decoding of ball, paddle, bricks and walls.
        """
        instances = {}

        ball = self.decode_ball(ram, timestep)
        if ball: instances[ball["id"]] = ball

        paddle = self.decode_paddle(ram, timestep)
        if paddle: instances[paddle["id"]] = paddle

        bricks = self.decode_bricks(ram, timestep)
        for brick in bricks.values():
            instances[brick["id"]] = brick

        # walls = self.decode_walls(ram, timestep)
        # for wall in walls.values():
        #     instances[wall["id"]] = wall

        return instances


######################
#                    #
#  Helper functions  #
#                    #
######################

def build_bricks_to_address():
    """
    Create a dictionary that has the tuple (row, column) as key and
    (address, bit_index) as value.

    {
        (row, column): (address, bit_index),
        ...
    }
    """
    first_address_indexes = [8, 9, "a", "b", "c", "d", "e", "f"]
    second_address_indexes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, "a", "b", "c", "d", "e", "f"]
    BRICKS_X_COLUMN = [1, 4, 4, 2, 4, 3]
    rows_to_address = {
        0: [],
        1: [],
        2: [],
        3: [],
        4: [],
        5: [],
    }

    done = False
    count = 0
    for i in first_address_indexes:
        if done: break
        for j in second_address_indexes:
            rows_to_address[count%6].insert(0, "0x{}{}".format(i, j))
            count += 1
            if i == "a" and j == 3:
                done = True
            if done: break

    bricks = {}
    col_index = 0
    for index, num_bricks in enumerate(BRICKS_X_COLUMN):
        for col_in_block in range(0, num_bricks):
            for row in range(0, 6):
                addr = rows_to_address[row][index]
                column = col_index + col_in_block

                # NOTE(JP): The structure of each block of bricks is not homogeneous,
                # therefore we need to treat each particular case.
                if index in [2, 5]:
                    bit_index = 6 - 2 * col_in_block
                elif index == 3:
                    bit_index = 2 - 2 * col_in_block
                else:
                    bit_index = 2 * col_in_block

                bricks[(row, column)] = (int(addr, 16), bit_index)

                # TODO(JP): uncomment to debug.
                # bricks[(row column)] = (hex(int(addr, 16)), 2*col_in_block)
                # print "{} : {}".format((row, column) , (hex(int(addr, 16)), bit_index))
        col_index += num_bricks

    return bricks
