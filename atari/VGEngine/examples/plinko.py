from vgengine import game
from vgengine.game import graphics, physics, control
import copy
import time
import math
import random
print physics._pymunk.moment_for_box(10, (10, 10))
scene = game.Scene(
	physics.Physics2D(),
	graphics.Graphics2D((400, 400)),
	control.Control()
)

scene.physics.space.gravity = (0, -500)
scene.graphics.camera.size = (400, 400)
scene.graphics.camera.background_color = (0, 0, 255)

def quit(scene, event):
	print 'quiting scene'
	scene.game.quit()

def on_click(scene, event):
	dx, dy = -200, 200
	x, y = event.pos
	y *= -1

	scene.room.add(new_ball(x+dx, y+dy))
	print x+dx, y+dy

scene.add_event_handler('quit', quit)
scene.add_event_handler('click', on_click)

def new_ball(x=0, y=0):
	go = game.GameObject(
		physics.Body2D(20),
		physics.CircleShape2D(5),
		graphics.CircleSprite2D(5)
	)
	go.body.position = (x, y)
	return go

def new_peg(x=0, y=0):
	go = game.GameObject(
		physics.StaticBody2D(),
		physics.BoxShape2D((2, 2)),
		graphics.RectSprite2D((2, 2))
	)
	go.body.angle = .707
	go.body.position = (x, y)
	return go

def new_wall(x=0, y=0):
	go = game.GameObject(
		physics.StaticBody2D(),
		physics.BoxShape2D((5, 100)), 
		graphics.RectSprite2D((5, 100))
	)
	go.body.position = (x, y)
	return go

pegs = [new_peg(x*25+12.5*(y%2), y*40) for x in xrange(-5, 6) for y in xrange(-2, 5)]
walls = [new_wall(x*25, -150) for x in xrange(-5, 6)]

platform = game.GameObject(
	physics.StaticBody2D(),
	physics.BoxShape2D((400, 5)),
	graphics.RectSprite2D((400, 5)),
)

platform.body.position = (0, -200)

scene.add(platform)
scene.add(*pegs)
scene.add(*walls)

basic_game = game.Game(scene)

basic_game.run()