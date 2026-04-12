from vgdl import *
import random
from IPython import embed
# I've finally decided, that conditions just need to return True or False.
# It's your job to make sure you're passing in the right types
# TODO: Add examples of use cases.
from absl import logging

@condition(VGDLObject, VGDLObject)
def Collision(scene, instance1, instance2):
	'''
	TESTEVAL: Works
	Checks whether two game objects have collided according to
	Pymunk's collision handlers.
	'''
	for shape1 in instance1.body.shapes:
		for shape2 in instance2.body.shapes:
			if shape1 in shape2.collision_set:
				# print "collision", shape1._parent, shape2._parent
				# embed()
				return True
	return False

@condition(VGDLObject, VGDLObject)
def StartCollision(scene, instance1, instance2):
	'''
	TESTEVAL: Works
	Checks whether two game objects have begun colliding
	according to Pymunk's collision handlers.
	'''
	for shape1 in instance1.body.shapes:
		for shape2 in instance2.body.shapes:
			if shape1 in shape2.collision_set:
				if shape2.collision_set[shape1].time == 0:
					return True
	return False

@condition(VGDLObject, VGDLObject)
def EndCollision(scene, instance1, instance2):
	'''
	TESTEVAL: Works
	Checks whether two game objects have stopped colliding
	according to Pymunk's collision handlers. Specifically tests
	for the moment the two game objects have stopped colliding.
	'''
	for shape1 in instance1.body.shapes:
		for shape2 in instance2.body.shapes:
			if shape1 in shape2.separation_set:
				return True
	return False

@condition(VGDLObject, VGDLObject, Number)
def Adjacent(scene, instance1, instance2, threshold):
	'''
	TESTEVAL: Works
	Checks whether two game objects' distance from each other
	is below a specified threshold.
	'''
	if instance1 == instance2:
		return False
	distance = instance1.position.get_distance(instance2.position)
	# Becuase pymunk uses precise floating-point calculations for
	#	object locations, we need to round to less sig figs to get
	#	the desired behavior we want. I chose 3 arbitrarily.
	distance = round(distance, 3)
	threshold = round(threshold, 3)
	return distance <= threshold

ADJACENCY_OFFSETS = {
	'LEFT': [(-1, 0)],
	'RIGHT': [(1, 0)],
	'UP': [(0, 1)],
	'DOWN': [(0, -1)],
	'HORIZONTAL': [(-1, 0), (1, 0)],
	'VERTICAL': [(0, 1), (0, -1)],
	'CARDINAL': [(0, 1), (0, -1), (1, 0), (-1, 0)],
	'DIAGONAL': [(1, 1), (-1, -1), (-1, 1), (1, -1)],
	'ALL': [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (-1, 1), (1, -1)],
}

@condition(VGDLObject, VGDLObject, String)
def GridAdjacent(scene, test, focus, direction='ALL'):
	'''
	Checks if two game objects are right next to each other on a grid.
	Assumes object are on a `grid` sized grid.

	For possible values of `direction` check the `ADJACENCY_OFFSETS` dictionary.
	'''

	grid = max(focus.grid, test.grid)
	tol = min(focus.grid, test.grid)

	dx, dy = test.position - focus.position

	# If any dimension is beyond any adjacency.
	if not all(abs(v) <= grid + tol for v in (dx, dy)):
		return False

	# We want at least one dimension to be non-overlapping.
	if not any(abs(v) >= grid - tol for v in (dx, dy)):
		return False

	# Round off the offset.
	cell_offset = tuple(int(round(v / grid)) for v in (dx, dy))

	criteria = ADJACENCY_OFFSETS[direction]

	return cell_offset in criteria

def is_close(a, b, tol=1e-3):
	return abs(a - b) <= tol

@condition(VGDLObject, VGDLObject)
def GridOverlap(scene, test, focus):
	# Do a very fast sanity check first. Most overlap calls will never return True,
	# so we weed out False calls early.
	if focus.shape not in test.shape.collision_set:
		return False

	# Update the bounding boxes.
	focus.shape.cache_bb()
	test.shape.cache_bb()

	# Find center deltas.
	dx, dy = test.position - focus.position

	# Find AABBs.
	r1 = focus.shape.bb
	r2 = test.shape.bb

	# logging.info( (abs(dx) < ((r1.right - r1.left) / 2 + (r2.right - r2.left) / 2)) and (
	# 	abs(dy) < ((r1.top - r1.bottom) / 2 + (r2.top - r2.bottom) / 2)
	# ))
	return (abs(dx) < ((r1.right - r1.left) / 2 + (r2.right - r2.left) / 2)) and (
		abs(dy) < ((r1.top - r1.bottom) / 2 + (r2.top - r2.bottom) / 2)
	)

@condition(VGDLObject)
def Grounded(scene, instance):
	'''
	TESTEVAL: Works
	Checks whether a gsame object is on top of another game object.
	i.e. whether it is 'grounded'.
	'''
	return any([cd.normal == (0, -1) for cd in list(instance.body.shapes)[0].collision_set.itervalues()])

@condition(VGDLObject, VGDLObject, Number, Operator)
def Distance(scene, instance1, instance2, value, operator):
	'''
	TESTEVA: Works
	Determines whether the distance between two game objects is equal,
	above, below, or not equal to some specified value.
	'''
	distance = instance1.position.get_distance(instance2.position)
	return operator(distance, value)

@condition(VGDLObject, VGDLObject, VGDLProperty, Operator, Number)
def CompareProperty(scene, instance1, instance2, prop, operator, comparison_index=None):
	'''
	TESTEVAL: Works
	Compares two game objects according to a shared property.
	'''
	v1 = getattr(instance1, prop)
	v2 = getattr(instance2, prop)
	if comparison_index is not None:
		v1, v2 = v1[comparison_index], v2[comparison_index]
	return operator(v1, v2)

@condition(VGDLObject, VGDLProperty, Number, Operator)
def PropertyEval(scene, instance, prop, value, operator):
	'''
	TESTEVAL: Works
	Evaluates the state of a specified property of a game object.
	'''
	return operator(getattr(instance, prop), value)

@condition(VGDLObject, String)
def ActionSetEval(scene, instance, name):
	return name in [a.name for a in instance.controller.actionsets]

@condition(VGDLObject, VGDLProperty, String, Number)
def InventoryEval(scene, instance, prop, item, value):
	'''
	TESTEVAL: Works
	Evaluates the state of a specified item within the inventory of
	a game object.
	'''
	return getattr(instance, prop)[item] == value

@condition(VGDLObject, VGDLProperty, Number, Number, Operator)
def VectorEval(scene, instance, vector_prop, position, value, operator):
	'''
	Evaluates the state of a vector property of a game object.
	'''
	v = getattr(instance, vector_prop)
	return operator(v[position], value)

@condition(VGDLCollection, Number, Operator)
def InstanceCount(scene, vgdl_collection, value, operator):
	'''
	TESTEVAL: Works
	Returns the number of instances of the specified class of objects
	in the current game being played.
	'''
	return operator(len(vgdl_collection), value)

@condition(VGDLObject, String)
def ControllerEval(scene, instance, key_press):
	# logging.info(instance.body.force)
	return

@condition()
def AlwaysTrue(scene):
	'''
	TESTEVAL: Works
	Always returns true.
	'''
	return True

@condition(Number)
def SometimesTrue(scene, probability):
	'''
	TESTEVAL: Works
	Returns true according to a probability.
	'''
	assert probability < 1
	if random.random() < probability:
		return True
	return False

FREEZE_RULE_NAME = 'LastMoveWasGrid'
@condition(VGDLObject)
def LastMoveWasGrid(scene, instance):
	'''
	TESTEVAL: Works
	Returns whether the last move a game object made was a GridMove
	or not.
	'''
	return instance.last_move_was_grid


@condition(VGDLObject)
def EOS(scene, instance):
	'''
	TESTEVAL: Works
	Checks whether the object is out of the end-of-screen (EOS) bounds.
	'''

	# eos = None disables it.
	if not scene.eos:
		return False

	left, right, top, bottom = scene.eos

	return not (
		left <= instance.position.x <= right and top <= instance.position.y <= bottom)
