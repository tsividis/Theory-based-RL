
#####################
#                   #
#      IMPORTs      #
#                   #
#####################

import random
import os

# Third party
from absl import logging
from absl import flags
from IPython import embed
import numpy as np

# Local
from vgdl.vgdl_property import VGDLComponent as _VGDLComponent
from vgengine.systems.control import Controller as _Controller
from vgengine.systems.control import ActionSet as _ActionSet

from vgengine.systems.physics import Body as _Body
from vgengine.systems.physics import Shape as _Shape
from vgengine.systems.graphics import Sprite as _Sprite, load_image
from vgengine.systems import graphics, control, physics

from inference.agent import Agent as _Agent
from inference.basic_agent import BasicAgent as _BasicAgent


#####################
#                   #
#    Controllers    #
#                   #
#####################


class Controller(_Controller):
	default_inputs = {
		'LEFT': control.Keyboard.K_LEFT,
		'RIGHT': control.Keyboard.K_RIGHT,
		'UP': control.Keyboard.K_UP,
		'DOWN': control.Keyboard.K_DOWN,
		'SPACE': control.Keyboard.K_SPACE,
		'NONE': None
	}

	class Keyboard(control.Keyboard):
		def __init__(self):
			super(control.Keyboard, self).__init__()
			self.controller_type = "Keyboard"

		def reset(self, pressed=set(), last_pressed=set(), **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed

	class CooldownKeyboard(control.Keyboard):
		def __init__(self, cooldown=1):
			super(control.Keyboard, self).__init__()
			self.controller_type = "Keyboard"
			self.cooldown = cooldown
			self.cooldown_timer = 1

		def get_cooldown_status(self):
			return self.cooldown_timer >= self.cooldown

		def press(self, inputs):
			if self.get_cooldown_status():
				self.cooldown_timer = 0
				super(control.Keyboard, self).press(inputs)
			else:
				self.cooldown_timer += 1
				super(control.Keyboard, self).press()

		def reset(self, pressed=set(), last_pressed=set(), cooldown_timer=0, **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed
			self.cooldown_timer = cooldown_timer

	class DampingKeyboard(control.Keyboard):
		def __init__(self, damping_ratio=0.0):
			super(control.Keyboard, self).__init__()
			self.controller_type = "Keyboard"
			self.damping_ratio = damping_ratio

		def press(self, inputs):
			if inputs == None:
				self.damp()
			super(control.Keyboard, self).press(inputs)

		def damp(self):
			self.parent.damp(self.damping_ratio)

		def reset(self, pressed=set(), last_pressed=set(), **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed


	class DampingCooldownKeyboard(control.Keyboard):
		def __init__(self, damping_ratio=0.0, cooldown=1):
			super(control.Keyboard, self).__init__()
			self.controller_type = "Keyboard"
			self.damping_ratio = damping_ratio
			self.cooldown = cooldown
			self.cooldown_timer = 1

		def get_cooldown_status(self):
			return self.cooldown_timer >= self.cooldown

		def press(self, inputs):
			if inputs == None:
				self.damp()

			if self.get_cooldown_status():
				self.cooldown_timer = 0
				super(control.Keyboard, self).press(inputs)
			else:
				self.cooldown_timer += 1
				self.complete_stop()
				super(control.Keyboard, self).press()

		def damp(self):
			self.parent.damp(self.damping_ratio)

		def complete_stop(self):
			self.parent.damp(.99)

		def reset(self, pressed=set(), last_pressed=set(), cooldown_timer=0, **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed
			self.cooldown_timer = cooldown_timer

	class DampingAlternatingKeyboard(control.Keyboard):
		def __init__(self, damping_ratio=0.0, cooldown=1):
			super(control.Keyboard, self).__init__()
			self.controller_type = "Keyboard"
			self.damping_ratio = damping_ratio
			self.cooldown = cooldown
			self.cooldown_timer = 1
			self.first_move = True
			self.velocity = np.zeros(2) #self.get_object_velocity() #  # NOTE(JP): do we need to init with parent's velocity

		def move(self):
			return self.cooldown_timer >= self.cooldown

		def press(self, inputs):
			if self.move():
				self.set_object_velocity(self.velocity)
				if inputs == None:
					self.damp()
				super(control.Keyboard, self).press(inputs)
				self.cooldown_timer = 0
			else:
				self.save_velocity(self.get_object_velocity())
				self.parent.stop()
				self.cooldown_timer += 1

		def get_object_velocity(self):
			return self.parent.velocity

		def set_object_velocity(self, v):
			if self.first_move:
				self.first_move = False
				return
			self.parent.velocity = v

		def save_velocity(self, v):
			self.velocity = v

		def damp(self):
			self.parent.damp(self.damping_ratio)

		def complete_stop(self):
			self.parent.damp(.99)

		def reset(self, pressed=set(), last_pressed=set(), cooldown_timer=0, **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed
			self.cooldown_timer = cooldown_timer



	class Agent(_Agent):
		# Note: agent controller is imported from the inference folder
		pass

	class BasicAgent(_BasicAgent):
		# Note: agent controller is imported from the inference folder
		pass

	class Random(_Controller):
		def __init__(self, p_action=1.0, cooldown=0, **kwargs):
			"""p_action is the probablity that this controller will press any key
			for every timestep."""

			super(Controller.Random, self).__init__(**kwargs)
			self.controller_type="Random"
			self.p_action = p_action
			self.cooldown = cooldown
			self.cooldown_timer = 0

		def get_cooldown_status(self):
			if self.cooldown_timer >= self.cooldown:
				# Reset the timer
				self.cooldown_timer = 0
				return True  # Take an action.

			self.cooldown_timer += 1
			return False  # Don't take action.

		def update(self, **kwargs):
			if not self.get_cooldown_status():
				return

			if random.random() > self.p_action:
				return

			key = random.choice([
				control.Keyboard.K_RIGHT,
				control.Keyboard.K_LEFT,
				control.Keyboard.K_UP,
				control.Keyboard.K_DOWN,
			])

			self.press(key)

		def reset(self, p_action=1.0, cooldown_timer=0, **kwargs):
			self.pressed = set()
			self.last_pressed = set()
			self.p_action = p_action
			self.cooldown_timer = cooldown_timer

	class Walker(_Controller):
		def __init__(self, direction, cooldown=0, **kwargs):
			super(Controller.Walker, self).__init__()
			assert direction in Controller.default_inputs , "unknown direction for Walker!"
			self.controller_type="Walker"
			self.walking_direction = direction
			self.cooldown = cooldown
			self.cooldown_timer = 0

		def get_cooldown_status(self):
			if self.cooldown_timer >= self.cooldown:
				# Reset the timer
				self.cooldown_timer = 0
				return True  # Take an action.

			self.cooldown_timer += 1
			return False  # Don't take action.

		def update(self, **kwargs):
			if not self.get_cooldown_status():
				return

			self.last_pressed = set()
			self.pressed = set()
			self.press(Controller.default_inputs[self.walking_direction])

		def reset(self, pressed=set(), last_pressed=set(), walking_direction="RIGHT", cooldown_timer=0, **kwargs):
			self.pressed = pressed
			self.last_pressed = last_pressed
			self.walking_direction = walking_direction
			self.parent.direction = walking_direction
			self.cooldown_timer = cooldown_timer

	class Timer(_Controller):
		def __init__(self, time, **kwargs):
			super(Controller.Timer, self).__init__()
			self.time = time

		def update(self, **kwargs):
			if self.time == 0:
				self.press(control.Keyboard.K_SPACE)
			self.time -= 1

	class NoneController(_Controller):
		"""Will we need this?
		"""
		pass

	class ChaserController(_Controller):
		"""
		NOTE: constraint on repeating moves doesn't make sense in pacman.
		"""
		def __init__(self, target_class_name, flee=False, cooldown=4, **kwargs):
			super(Controller.ChaserController, self).__init__()
			self.controller_type="ChaserController"
			self.target_class_name = target_class_name
			self.flee = flee
			self.move_map = {control.Keyboard.K_LEFT: physics.Vec2d(-1, 0),
							 control.Keyboard.K_RIGHT: physics.Vec2d(1, 0),
							 control.Keyboard.K_DOWN: physics.Vec2d(0, -1),
							 control.Keyboard.K_UP: physics.Vec2d(0, 1)}

			self.last_moves = set()

			self.cooldown = cooldown
			self.cooldown_timer = 0
			# self.last_pressed = set()

		def get_cooldown_status(self):
			if self.cooldown_timer >= self.cooldown:
				# Reset the timer
				self.cooldown_timer = 0
				return True  # Take an action.

			self.cooldown_timer += 1
			return False  # Don't take action.

		def update(self, **kwargs):
			if not self.get_cooldown_status():
				return
			dist = None
			parent = self.parent
			targets = parent.scene.collections[self.target_class_name]
			min_dist = float('inf')
			closest_target = None

			if targets:
				for target in targets:
					dist = target.position.get_distance(parent.position)
					if dist < min_dist:
						closest_target = target
						min_dist = dist
				action_set = parent.get_components(_ActionSet)[0]

				candidates = []

				for move, direction in self.move_map.iteritems():
					# compare with CLOSEST_TARGET
					move_distance = closest_target.position.get_distance(parent.position+direction)
					cond = move_distance > min_dist if self.flee else move_distance < min_dist

					if move in self.last_moves:
						pass
						# self.last_moves.remove(move)
					if cond: #elif
						candidates.append(move)

				if len(candidates):
					# NOTE: uncomment to make chasers deterministic
					# seed = dist if dist else 73
					# random.seed(seed)

					best_move = random.choice(candidates)
					# best_move = max(candidates)
					self.last_moves.add(best_move)
					self.press(best_move)

		def reset(self, target_class_name=None, flee=False, cooldown_timer=0, **kwargs):
			self.pressed = set()
			self.last_pressed = set()
			self.cooldown_timer = 0

	class RandomShootingWalker(_Controller):
		"""
		Controller for aliens.
		"""
		def __init__(self, direction, p_action=0.05, cooldown=0, **kwargs):
			super(Controller.RandomShootingWalker, self).__init__()
			assert (
				direction in Controller.default_inputs
			), "unknown direction for Walker!"
			self.controller_type="RandomShootingWalker"
			self.walking_direction = direction
			self.cooldown = cooldown
			self.cooldown_timer = 0
			self.p_action = p_action
			self.shoot_direction = "DOWN"

		def get_cooldown_status(self):
			if self.cooldown_timer >= self.cooldown:
				# Reset the timer
				self.cooldown_timer = 0
				return True  # Take an action.
			self.cooldown_timer += 1
			return False  # Don't take action.

		def update(self, **kwargs):
			if not self.get_cooldown_status():
				return
			self.last_pressed = set()
			self.pressed = set()

			self.press(Controller.default_inputs[self.walking_direction])
			if random.random() > self.p_action:
				return
			key = control.Keyboard.K_SPACE
			self.press(key)

		def reset(self, direction=None, p_action=0.05, cooldown_timer=0, **kwargs):
			self.pressed = set()
			self.last_pressed = set()
			self.walking_direction = direction
			self.parent.direction = walking_direction
			self.cooldown_timer = cooldown_timer
			self.p_action = p_action

class Body(_Body):
    Static = physics.StaticBody2D
    Kinematic = physics.KinematicBody2D

    class Dynamic(physics.Body2D):
        def __init__(self):
            super(Body.Dynamic, self).__init__(mass=10)


class Shape(_Shape):
    Rect = physics.RectShape2D
    Square = physics.SquareShape2D
    Circle = physics.CircleShape2D
    DRect = physics.DirectionalRect2D
    LRect = physics.LayeredRect2D


class Sprite(_Sprite):
    class Image(graphics.Sprite2D):
        def __init__(self, image_file):
            image = load_image(os.path.join('images', image_file))
            super(Sprite.Image, self).__init__(image)
            self.shape_name = 'image'

    class Rect(graphics.RectSprite2D):
        def __init__(self, x, y):
            super(Sprite.Rect, self).__init__((int(x), int(y)))
            self.shape_name = 'rect'

    class Square(graphics.RectSprite2D):
        def __init__(self, s):
            super(Sprite.Square, self).__init__((int(s), int(s)))
            self.shape_name = 'square'

    class Circle(graphics.CircleSprite2D):
        def __init__(self, r):
            super(Sprite.Circle, self).__init__(int(r))
            self.shape_name = 'circle'

    class Poly(graphics.PolySprite2D):
        def __init__(self):
            # NOTE: This is a work around for now. Please update how
            #	tuples can be parsed in VGDL descriptions so that
            #	tuples can be passed as arguments into Poly sprites.
            v = [(20, 40), (40, 0), (0, 0)]
            super(Sprite.Poly, self).__init__(v)


class Actionset(_ActionSet):
    pass
