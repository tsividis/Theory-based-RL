"""
pong_decoder.py
----
Pong RAM Reverse Engineering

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
BALL_X = address_index(0xB1)
BALL_Y = address_index(0xB6)

DECODED_RIGHT_PADDLE_X = 141
RIGHT_PADDLE_Y = address_index(0xB3) # TODO:

DECODED_LEFT_PADDLE_X = 17
LEFT_PADDLE_Y = address_index(0x95) # TODO: b2 als contains the information but it's not modifiable

# Offsets for positional values in RAM state.
X_OFFSET = -49
Y_OFFSET = -14

# Shape information for objects
# -----
SCREEN_WIDTH = 160
SCREEN_HEIGHT = 210

BALL_WIDTH = 2
BALL_HEIGHT = 4

RIGHT_PADDLE_WIDTH = 4
RIGHT_PADDLE_HEIGHT = 16

LEFT_PADDLE_WIDTH = 4
LEFT_PADDLE_HEIGHT = 16

TOP_WALL_WIDTH = 160
TOP_WALL_HEIGHT = 10

BOTTOM_WALL_WIDTH = 160
BOTTOM_WALL_HEIGHT = 16


# Instantiate objects
# -----
TOP_WALL_RECT = pygame.Rect(0, 24, TOP_WALL_WIDTH, TOP_WALL_HEIGHT)
BOTTOM_WALL_RECT = pygame.Rect(0, 194, BOTTOM_WALL_WIDTH, BOTTOM_WALL_HEIGHT)


# Object ids and class information
# -----

INITIAL_RIGHT_PADDLE_ID = 500
RIGHT_PADDLE_CLASS_NAME = "500"

INITIAL_BALL_ID = 600
BALL_CLASS_NAME = "600"

INITIAL_LEFT_PADDLE_ID = 300
LEFT_PADDLE_CLASS_NAME = "300"

INITIAL_TOP_WALL_ID = 800
TOP_WALL_CLASS_NAME = "800"

INITIAL_BOTTOM_WALL_ID = 900
BOTTOM_WALL_CLASS_NAME = "900"


#####################
#                   #
#      Decoder      #
#                   #
#####################

class PongDecoder(Decoder):
    """Decoder for pong.
    """

    def __init__(self):
        super(PongDecoder, self).__init__()
        self.instances = {}
        # self.brick_grid = build_bricks_to_address()
        self.classes = self.build_classes()

        # TODO(JP): I think I won't be needing this section
        self.next_right_paddle_id = INITIAL_RIGHT_PADDLE_ID
        self.next_left_paddle_id = INITIAL_LEFT_PADDLE_ID
        self.next_ball_id = INITIAL_BALL_ID
        self.next_top_wall_id = INITIAL_TOP_WALL_ID
        self.next_bottom_wall_id = INITIAL_BOTTOM_WALL_ID

        self.next_ball_id_used = False
        self.next_left_paddle_id_used = False


    def build_classes(self):
        return [
            (RIGHT_PADDLE_CLASS_NAME, True), # AGENT
            (LEFT_PADDLE_CLASS_NAME, True),
            (BALL_CLASS_NAME, True),
            (TOP_WALL_CLASS_NAME, False),
            (BOTTOM_WALL_CLASS_NAME, False),
        ]

    def decode_right_paddle(self, ram, timestep):
        paddle_id = self.next_right_paddle_id

        x = DECODED_RIGHT_PADDLE_X - 1
        y = ram[RIGHT_PADDLE_Y] + Y_OFFSET

        bb = pygame.Rect(x, y, RIGHT_PADDLE_WIDTH, RIGHT_PADDLE_HEIGHT)

        if paddle_id in self.instances:
            self.instances[paddle_id].update(bb, timestep)
        else:
            self.instances[paddle_id] = Object(
                paddle_id, RIGHT_PADDLE_CLASS_NAME, bb, timestep)

        return self.instances[paddle_id].get_info_dict()

    def decode_left_paddle(self, ram, timestep):
        # NOTE(JP): Ball presence in screen is codified in memory address that contains
        # Y-axis information.
        if ram[LEFT_PADDLE_Y] == 0:
            if self.next_left_paddle_id_used:
                self.next_left_paddle_id_used = False
                self.next_left_paddle_id += 1
            return {}

        self.next_left_paddle_id_used = True

        paddle_id = self.next_left_paddle_id

        x = DECODED_LEFT_PADDLE_X - 1
        y = ram[LEFT_PADDLE_Y] + Y_OFFSET - 1

        bb = pygame.Rect(x, y, LEFT_PADDLE_WIDTH, LEFT_PADDLE_HEIGHT)

        if paddle_id in self.instances:
            self.instances[paddle_id].update(bb, timestep)
        else:
            self.instances[paddle_id] = Object(
                paddle_id, LEFT_PADDLE_CLASS_NAME, bb, timestep)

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
        x = ram[BALL_X] + X_OFFSET
        y = ram[BALL_Y] + Y_OFFSET
        bb = pygame.Rect(x, y, BALL_WIDTH, BALL_HEIGHT)
        ball_id = self.next_ball_id

        if self.next_ball_id in self.instances:
            self.instances[ball_id].update(bb, timestep)
        else:
            self.instances[ball_id] = Object(ball_id, BALL_CLASS_NAME, bb, timestep)

        return self.instances[ball_id].get_info_dict()



    def decode_walls(self, ram, timestep):
        """We are not updating the wall objects is that weird?
        """
        walls = {}
        walls_objects = [
            Object(INITIAL_TOP_WALL_ID, TOP_WALL_CLASS_NAME, TOP_WALL_RECT, timestep),
            Object(INITIAL_BOTTOM_WALL_ID, BOTTOM_WALL_CLASS_NAME, BOTTOM_WALL_RECT, timestep),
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

        right_paddle = self.decode_right_paddle(ram, timestep)
        if right_paddle: instances[right_paddle["id"]] = right_paddle

        left_paddle = self.decode_left_paddle(ram, timestep)
        if left_paddle: instances[left_paddle["id"]] = left_paddle

        # walls = self.decode_walls(ram, timestep)
        # for wall in walls.values():
        #     instances[wall["id"]] = wall

        return instances