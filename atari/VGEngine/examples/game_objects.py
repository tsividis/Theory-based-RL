from vgengine import game
from vgengine.game import graphics, physics, control
import copy
import time
import math
import random

scene = game.Scene(
	physics.Physics2D(),
	graphics.Graphics2D((400, 400)),
	control.Control()
)

# scene.physics.space.gravity = (0, -200)
scene.graphics.camera.size = (400, 400)
scene.graphics.camera.background_color = (0, 0, 255)

def quit(scene, event):
	print 'quiting scene'
	scene.game.quit()

def escape(scene, event):
	if event.key == control.Keyboard.K_ESCAPE:
		scene.game.quit()

# def reduce_cheese(scene, event):
# 	resource_cmps = event.game_objects[0].get_components(resources.Resource)
# 	if resource_cmps:
# 		resource_cmps[0].value -= 1

def print_resource(scene, event):
	# print  event, event.resource
	pass

def print_event(scene, event):
	# print event
	pass


scene.add_event_handler('quit', quit)
scene.add_event_handler('keydown', escape)
# scene.add_event_handler('collision', reduce_cheese)
scene.add_event_handler('separation', print_event)
scene.add_event_handler('collision', print_event)
scene.add_event_handler('sensor', print_event)

def thrust(direction):
	def apply_thrust(go):
		go.body.apply_force_at_world_point(physics.Vec2d(direction)*5000, 
											go.body.position)
	return apply_thrust

def move(direction):
	def apply_direction(go):
		go.body.velocity = physics.Vec2d(direction)*500
		# if hasattr(go, 'name'):
			# print direction
			# print go.body.velocity
	return control.Action(apply_direction, False)


def print_action(go):
	# print go
	go.body.velocity = physics.Vec2d((1, 0))*500
	# print go.body.velocity

Keyboard = control.Keyboard


class RandomController(control.Controller):
	def update(self, **kwargs):
		super(RandomController, self).update(**kwargs)
		self.release(control.LEFT)
		self.release(control.RIGHT)
		rnd = random.random() 
		if rnd < .33:
			self.press(control.RIGHT)
		elif rnd > .33 and rnd < .66:
			self.press(control.LEFT)

ball = game.GameObject()
ball.add(physics.Body2D(10))
ball.add(physics.CircleShape2D(2))
circle_sprite = graphics.CircleSprite2D(10)
circle_sprite.color_image(255, 0, 0)
circle_sprite.color_image(0, 255, 0)
ball.add(circle_sprite)

ball.body.mass = 20
ball.body.position = (0, 0)
ball.body.velocity = (100, -150)
ball.body.angle = 0
shape = ball.get_components(physics.Shape)[0]
shape.elasticity = 1
shape.friction = 1

actionset1 = control.ActionSet({(Keyboard.K_LEFT, ): move((-1, 0 )),
		   			            (Keyboard.K_RIGHT, ): move((1, 0 )),
			   		             None : move(( 0, 0 ))})

actionset2 = control.ActionSet({(Keyboard.K_LEFT, ): move((-1, 0 )),
		   			            (Keyboard.K_RIGHT, ): move((1, 0 )),
			   		             None : move(( 0, 0 ))})

platform = game.GameObject(
	physics.KinematicBody2D(),
	physics.RectShape2D(50, 10),
	graphics.RectSprite2D((50, 10)),
	Keyboard(),
	actionset1
)

platform.name = 'name'

shape = platform.get_components(physics.Shape)[0]
shape.elasticity = 1

platform.body.position = (0, -150)

platform2 = game.GameObject(
	physics.KinematicBody2D(),
	physics.RectShape2D(50, 10),
	graphics.RectSprite2D((50, 10)),
	RandomController(),
	actionset2
)

shape = platform2.get_components(physics.Shape)[0]
shape.elasticity = 1
platform2.body.position = (0, 150)

wall1 = game.GameObject(
	physics.StaticBody2D(),
	physics.RectShape2D(10, 400),
	graphics.RectSprite2D((10, 400))
)
shape = wall1.get_components(physics.Shape)[0]
shape.elasticity = 1

wall1.body.position = (-200, 0)

wall2 = game.GameObject(
	physics.StaticBody2D(),
	physics.RectShape2D(10, 400),
	graphics.RectSprite2D((10, 400))
)
shape = wall2.get_components(physics.Shape)[0]
shape.elasticity = 1

wall3 = game.GameObject(
	physics.StaticBody2D(),
	physics.RectShape2D(10, 400),
	graphics.RectSprite2D((10, 400))
)
shape = wall3.get_components(physics.Shape)[0]
shape.elasticity = 1

brick = game.GameObject(
	physics.StaticBody2D(),
	physics.RectShape2D(20, 10),
	graphics.RectSprite2D((20, 10))
)

line = game.GameObject(
	physics.StaticBody2D(),
	physics.LineSegment((0, 0), (0, 10), 1),
	graphics.LineSegment((0, 0), (0, 10), 1)
)
def print_success(scene, condition):
	print 'condition met', condition.something


brick.body.position = (0, 20)
wall2.body.position = (200, 0)
wall3.body.position = (0, 200)
wall3.body.angle = 90

scene.add(ball, platform, wall1, wall2, wall3, brick, line)
basic_game = game.Game(scene)

basic_game.run(display=graphics.Graphics2D.create_display((400, 400), graphics.Graphics2D.RESIZABLE), fps=60, flags=graphics.Graphics2D.RESIZABLE)

