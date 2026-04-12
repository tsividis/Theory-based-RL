#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from math import degrees as _deg
from math import radians as _rad
import numpy as np
# Third party
from IPython import embed
import pymunk

# Local
from vgengine.game import GameObject, graphics, physics, control
from vgtranspiler.lexicon.vgdl.vgdl_property import *
from vgengine.systems.control import Controller as _Controller

CONTROLLER_DEFAULT_ATTR = ['keys', '_parent', 'pressed', '_system']


def velocity_update_factory(max_velocity=None, damping=None, ang_damping=None):
	'''Returns a velocity update function with max_velocity and damping values built
	into it. If None is specified, that feature is disabled.
	'''

	def velocity_func(body, gravity, _damping, dt):
		pymunk.Body.update_velocity(body, gravity, 1.0, dt)

		if damping:
			body.velocity *= damping

		if ang_damping:
			body.angular_velocity *= ang_damping

		if max_velocity:
			l = body.velocity.length
			if l > max_velocity:
				scale = max_velocity / l
				body.velocity = body.velocity * scale

	return velocity_func


class VGDLObject(GameObject):
	'''
	The actual object in the game. An instance of this is an actual instance
	of the object in the game (like a ball floating on the screen).
	'''
	def __init__(self, position, orientation, *components, **properties):
		GameObject.__init__(self, *components)

		# Disables snap to grid.
		self.grid = -1
		self.relative = False

		# If we have a grid game, we'd like to turn off all collisions.
		# This can be overridden later in the `set_state` call.
		if self.grid > 0:
			self.mask = 0

		self.sensor = False
		self.age = 0
		# TODO(JP): Move controller setting to VGDL_Object.
		# Helps identify which Objects have a controller component.
		# This attribute should be updated in set_state if any of the
		# self.is_controller = False

		self.set_state(**properties)

		# can this be done any better?
		self.groups = []

		self.position = position
		self.last_position = position

		self.orientation = orientation
		self._scene = None
		self.last_move_was_grid = False
		# Direction of the last move. Orientation is the degree or angle that the object is pointing in.
		# 	BTW, this is only kept up to date / is updated by GridMove() in actions.py
		self.direction = "RIGHT"
		self.camera = None

		# Construct a custom velocity update function.
		# TODO(revalo): Maybe implement a custom setter and getter for this?
		if hasattr(self, 'body'):
			self.body.velocity_func = velocity_update_factory(
				max_velocity=properties.get('maxvelocity'),
				damping=properties.get('damping'),
				ang_damping=properties.get('angdamping'),
			)

	def damp(self, damping_ratio):
		"""Damping ratio is a negative value right now."""
		const = 1.0 + damping_ratio
		self.velocity = [self.velocity[0] * const, self.velocity[1] * const]


	def stop(self):
		self.velocity = [0.0, 0.0]

	def snapshot_position(self):
		# TODO(revalo): Perhaps all last state storages should have a nice snapshotting
		# function here.
		self.last_position = self.position

	@property
	def scene(self):
		return self._scene

	@property
	def name(self):
		return self.__class__.__name__

	@name.setter
	def name(self, new_name):
		return

	def set_state(self, **properties):
		for prop, val in properties.iteritems():
				if hasattr(self, prop):
					setattr(self, prop, val)

	def get_state(self):
		state = {}
		state['position'] = tuple(self.position)
		state['orientation'] = self.orientation
		state['velocity'] = tuple(self.velocity)
		state['color'] = self.color
		state['name'] = self.name
		state['age'] = self.age
		state['dirtyrect'] = tuple(self.sprite.rect)
		# state['image'] = str(self.sprite._image)
		# state['scale'] = self.sprite._scale
		# state['colored_image'] = str(self.sprite._colored_image)
		# state['colorarray_shape'] = np.shape(self.sprite._colorarray)
		state['all'] = str([(k, v) for k, v in self.sprite.__dict__.items() if k not in [
		                   '_basearray', '_colorarray']])
		# Controller objects
		# --------------------
		# iterate over attributes of object
		for name, attr in self.__dict__.iteritems():
			# if we have a controller type attribute then copy relevant information to state
			if isinstance(attr, _Controller):
				# set last_pressed for all controllers
				state['last_pressed'] = attr.last_pressed
				# copy relevant (non controller default attributes) information from
				# controller to state. Skip EMPA because it has a alot of information
				# that is not needed.
				if attr.name != "EMPA":
					for key, value in attr.__dict__.iteritems():
						if key not in CONTROLLER_DEFAULT_ATTR:
							state[key] = value

		return state

	def get_observable_state(self):
		state = {}

		# NOTE: Pt.1 Will get these from perception
		state['position'] = tuple(self.position)
		state['orientation'] = self.orientation
		state['velocity'] = tuple(self.velocity) # TODO: illegal. but it's fine for now
		state['color'] = self.color
		state['shape_name'] = self.sprite.shape_name
		state['age'] = self.age
		state['bounding_rect'] = ((self.shape.bb.left, self.shape.bb.top), (self.shape.bb.right, self.shape.bb.bottom))

		# NOTE: Pt.2 Don't come from perception but can be derived from simulator.
		# state['name'] = self.name  # TODO: is this illegal?
		# state['velocity'] = tuple(self.velocity) # TODO: illegal. but it's fine for now
		# if hasattr(self, 'controller'):
		# 	# if controller is not player save all the attribute to state.
		# 	if self.name != "Player":
		# 		for key, value in self.controller.__dict__.iteritems():
		# 			if key not in CONTROLLER_DEFAULT_ATTR:
		# 				state[key] = value
		# 	state['last_pressed'] = self.controller.last_pressed   # TODO: is this illegal?
		# 	if hasattr(self.controller, 'walking_direction'):
		# 		state['direction'] = self.controller.walking_direction   # TODO: is this illegal?
		# 	else:
		# 		state['direction'] = self.direction
		# else:
		# 	state['last_pressed'] = None
		# 	state['direction'] = None

		# NOTE: Pt.3 IDK
		# sprite_x, sprite_y = self.sprite.position
		# delta_x, delta_y = state['position'][0] - sprite_x, state['position'][1] - sprite_y
		# state['bounding_rect'] = ((self.sprite.rect.topleft[0] + delta_x, self.sprite.rect.topleft[1] + delta_y), \
		# (self.sprite.rect.bottomright[0] + delta_x, self.sprite.rect.bottomright[1] + delta_y))

		state['bounding_rect'] = ((self.shape.bb.left, self.shape.bb.top), (self.shape.bb.right, self.shape.bb.bottom))
		return state

	def get_active_state(self):
		state = {}
		state['position'] = tuple(self.position)
		state['orientation'] = self.orientation
		state['color'] = self.color
		state['velocity'] = tuple(self.velocity)
		state['age'] = self.age
		return state
	###
	### VGDL Components
	### These are components that can be assigned directly to an instance
	###

	"""
	VGDL Components
	These are components that can be assigned directly to an instance

		body = VGDLComponent(physics.Body)
		shape = VGDLComponent(physics.Shape)
		graphic = VGDLComponent(graphics.Sprite)
		controller = VGDLComponent(control.Controller)
		actionset = VGDLComponent(control.ActionSet)

	VGDL Properties
	These are properties that can be assigned directly to an instance
	"""
	@vgdlproperty(set(BodyType.values()), fmap=BodyType)
	def body_type(self):
		if hasattr(self, 'body'):
			return self.body.body_type

	@body_type.setter
	def body_type(self, new_body_type):
		if hasattr(self, 'body'):
			self.body.body_type = new_body_type

	@vgdlproperty(ContinuousPropertySpace((0, 255), dimension=3), Color)
	def color(self):
		for sprite in self.get_components(graphics.Sprite2D):
			return sprite.color

	@color.setter
	def color(self, new_color):
		for sprite in self.get_components(graphics.Sprite2D):
			sprite.color_image(*new_color)

	# Location
	@vgdlproperty(ContinuousPropertySpace(dimension=2))
	def position(self):
		if hasattr(self, 'body'):
			return self.body.position

	@position.setter
	def position(self, new_position):
		if hasattr(self, 'body'):
			self.body.position = new_position

	# Orientation
	@vgdlproperty(ContinuousPropertySpace((0,360), dimension=1))
	def orientation(self):
		if hasattr(self, 'body'):
			return _deg(self.body.angle) % 360

	@orientation.setter
	def orientation(self, new_orientation):
		if hasattr(self, 'body'):
			self.body.angle = _rad(new_orientation)

	# Velocity
	@vgdlproperty(ContinuousPropertySpace((-10000000, 10000000), dimension=2), fmap=Velocity) # HACK: change limit.
	def velocity(self):
		if hasattr(self, 'body'):
			return self.body.velocity

	@velocity.setter
	def velocity(self, new_velocity):
		if hasattr(self, 'body'):
			self.body.velocity = new_velocity

	# Mass
	@vgdlproperty(ContinuousPropertySpace((1, 100)))
	def mass(self):
		if hasattr(self, 'body'):
			return self.body.mass

	@mass.setter
	def mass(self, new_mass):
		if hasattr(self, 'body'):
			self.body.mass = new_mass

	# Gravity
	@vgdlproperty(ContinuousPropertySpace((-10000, 10000), dimension=2))
	def gravity(self):
		if hasattr(self, 'body'):
			return self.body.gravity

	@gravity.setter
	def gravity(self, new_gravity):
		if hasattr(self, 'body'):
			self.body.gravity = new_gravity

	# Elasticity
	@vgdlproperty(ContinuousPropertySpace((0, 1)))
	def elasticity(self):
		for shape in self.get_components(physics.Shape):
			return shape.elasticity

	@elasticity.setter
	def elasticity(self, new_elasticity):
		for shape in self.get_components(physics.Shape):
			shape.elasticity = new_elasticity

	# Friction
	@vgdlproperty(ContinuousPropertySpace((0, 1)))
	def friction(self):
		for shape in self.get_components(physics.Shape):
			return shape.friction

	@friction.setter
	def friction(self, new_friction):
		for shape in self.get_components(physics.Shape):
			shape.friction = new_friction

	# Drag
	@vgdlproperty(ContinuousPropertySpace((0, 1000), dimension=1))
	def drag(self):
		if hasattr(self, 'body'):
			return self.body.drag

	@drag.setter
	def drag(self, new_drag):
		if hasattr(self, 'body'):
			self.body.drag = new_drag

	# Collision Mask
	@vgdlproperty(range(2**4))
	def mask(self):
		for shape in self.get_components(physics.Shape):
			return shape.collision_mask

	@mask.setter
	def mask(self, new_mask):
		for shape in self.get_components(physics.Shape):
			shape.collision_mask = int(new_mask)

	#Collision Group
	@vgdlproperty()
	def collision_group(self):
		for shape in self.get_components(physics.Shape):
			return shape.collision_group

	@collision_group.setter
	def collision_group(self, new_collision_group):
		for shape in self.get_components(physics.Shape):
			shape.collision_group = int(new_collision_group)

	@vgdlproperty([True, False])
	def sensor(self):
		for shape in self.get_components(physics.Shape):
			return shape.sensor

	@sensor.setter
	def sensor(self, new_sensor):
		for shape in self.get_components(physics.Shape):
			shape.sensor = new_sensor



	def __repr__(self):
		return '<%r vgdl_object at %r>' % (self.__class__.__name__, self.position)
