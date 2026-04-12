from vgdl import *
from random import choice, uniform
from random import gauss
from random import uniform
from math import sin, cos, pi
from absl import logging
from IPython import embed
from vgengine.systems.control import Controller as _Controller

@effect()
def PauseGame(scene):
    '''
    TESTEVAL: Does not work. Throws "AttributeError: 'BasicScene'
    object has no attribute 'pause'".

    Pauses the game.
    '''
    scene.pause()


@effect()
def QuitGame(scene):
    scene._running = False # hopefully this is a BasicScene
    scene.game.quit()


@effect()
def WinGame(scene):
    '''
    TESTEVAL: Works
    Quits the game.
    '''
    # update attr
    scene._won = True
    if scene._deferred_quit == 0:
        if not scene._simulation:
            print "You won the game :)"
        scene._deferred_quit = 1
    # if scene.game:
    # scene.game.quit()


@effect()
def LoseGame(scene):
    '''
    TESTEVAL: Works
    Quits the game.
    '''
    # update attr
    scene._lost = True
    # scene._running = False
    if scene._deferred_quit == 0:
        if not scene._simulation:
            print "You lost the game :("
        scene._deferred_quit = 1
    # embed()

    # if scene.game:
    # scene.game.quit()

# @effect()
# def WinGame(scene):
#     '''
#     TESTEVAL: Works
#     Quits the game.
#     '''
#     if not scene._simulation:
#         print "You won the game :)"
#     # update attr
#     scene._won = True
#     if scene.game:
#         scene.game.quit()


# @effect()
# def LoseGame(scene):
#     '''
#     TESTEVAL: Works
#     Quits the game.
#     '''
#     if not scene._simulation:
#         print "You lost the game :("
#     # update attr
#     scene._lost = True
#     scene._running = False
#     if scene.game:
#         scene.game.quit()

@effect(VGDLObject, Value)
def ApplyImpulse(scene, instance, vector):
    '''
    TESTEVAL: Works
    Applies an impulse to a game object's body.
    '''
    instance.body.apply_impulse_at_local_point(vector, (0, 0))


@effect(VGDLObject, VGDLCollection)
def PullWith(scene, instance, vgdl_collection):
    '''
    TESTEVAL: Works
    Causes a specified game object to move with another game object.
    '''

    closest_item = min(
        vgdl_collection, key=lambda o: o.position.get_distance(instance.position))
    dx = closest_item.position.x - closest_item.last_position.x
    instance.position = (instance.position[0] + dx, instance.position[1])

@effect(VGDLObject, VGDLProperty, Number)
def IncrementAttribute(scene, instance, attr, value):
    '''
    TESTEVAL: Works
    Increments the value of a property of a game object by a specified
    value.
    '''
    setattr(instance, attr, getattr(instance, attr) + value)


@effect(VGDLObject, VGDLProperty, Number)
def MultiplyAttribute(scene, instance, attr, value):
    '''
    TESTEVAL: Works
    Increments the value of a property of a game object by multiplying
    it by a specified value.
    '''
    setattr(instance, attr, getattr(instance, attr) * value)


@effect(VGDLObject, VGDLProperty, Value)
def SetAttribute(scene, instance, prop, value):
    '''
    TESTEVAL: Works
    Sets the state of a property of a game object.
    '''
    if hasattr(instance, prop):
        setattr(instance, prop, value)

@effect(VGDLObject)
def InelasticWallCollision(scene, instance):
    '''
    TESTEVAL: Works
    set velocity of instance to 0
    '''
    instance.velocity = (0,0)

@effect(VGDLObject)
def Unknown(scene, instance):
    '''
    Unknown effect
    set velocity of instance to 0
    '''
    instance.velocity = (0,0)

@effect(VGDLObject, Value)
def SetPosition(scene, instance, value):
    '''
    TESTEVAL: Works
    Sets the position property of a game object.
    '''
    instance.position = value

@effect(VGDLObject, VGDLProperty)
def CycleAttribute(scene, instance, prop):
    '''
    TESTEVAL: Not sure how to use this
    Sets the state of a property of a game object to the state of
    another property of that game object.
    '''
    if hasattr(instance, prop):
        attrList = sorted(getattr(instance.__class__, prop).fmap.values())
        current_value = getattr(instance, prop)
        new_idx = (attrList.index(current_value) + 1) % len(attrList)
        setattr(instance, prop, attrList[new_idx])


#
# Could create problems with the physics? I know that objects
# that are directly on top of each other are resolved smoothly,
# but it could be weird.


@effect(VGDLObject)
def Clone(scene, instance):
    '''
    TESTEVAL: Doesn't work, in that it doesn't clone the object. See Butterflies.
    Makes a copy of the instance at the instance's location.

    '''
    if not hasattr(instance, 'cloned_on_this_timestep'):
        vgdl_class = scene.lexicon.classes[instance.name]
        position = instance.position
        orientation = instance.orientation
        new_instance = scene.add_instance_from_class(
            vgdl_class, position, orientation)
        new_instance.cloned_on_this_timestep = True
    else:
        del instance.cloned_on_this_timestep


@effect(VGDLObject)
def Kill(scene, instance):
    '''
    TESTEVAL: Works
    Removes the instance from the game.
    '''
    scene.remove_instance(instance)

@effect(VGDLCollection)
def KillAll(scene, collection):
    '''
    TESTEVAL: Does not kill the item used to trigger this condition.
    If you have Adjacent(A, B) > KillAll(Characters) and A and B are both
    members of the Characters superclass in the VGDL description, only
    A will be killed. You have to separate B from Characters in order to
    kill B.
    Removes all instances from the game.
    '''
    instances = [instance for instance in collection]
    for instance in instances:
        scene.remove_instance(instance)



@effect(VGDLObject)
def ReverseDirection(scene, instance):
    '''
    TESTEVAL: Works
    Reverses the direction of a Walker controller.
    '''
    CONTROLLERS_THAT_CHANGE_DIRECTION = ["Walker"]
    for name, attr in instance.__dict__.iteritems():
        if hasattr(attr, "controller_type"):
            if attr.controller_type in CONTROLLERS_THAT_CHANGE_DIRECTION:
                if isinstance(attr, _Controller):
                    # check if controller is a Walker if it is then change walking direction
                    if attr.walking_direction == 'RIGHT':
                        attr.walking_direction = 'LEFT'
                    elif attr.walking_direction == 'LEFT':
                        attr.walking_direction = 'RIGHT'
                    elif attr.walking_direction == 'UP':
                        attr.walking_direction = 'DOWN'
                    elif attr.walking_direction == 'DOWN':
                        attr.walking_direction = 'UP'


@effect(VGDLObject, Number)
def HorizontalTeleport(scene, instance, offset):
    '''
    TESTEVAL: Works
    Moves instance to another position
    '''
    x, y = instance.position

    instance.position = (-x - offset * (-1 if x > 0 else 1), y)

@effect(VGDLObject, Number)
def VerticalTeleport(scene, instance, offset):
    '''
    TESTEVAL: Works
    Moves instance to another position
    '''
    x, y = instance.position

    instance.position = (x, -y - offset * (-1 if y > 0 else 1))

@effect(VGDLObject, VGDLCollection)
def Teleport(scene, instance, vgdl_collection):
    '''
    TESTEVAL: Works
    Randomly moves instance to an instance of the collection
    '''

    teleport_position = choice(vgdl_collection).position
    instance.position = teleport_position

# TODO: It seems that Spwan and SpawnOnInstance are equivalent.
@effect(VGDLClass, VGDLObject)
def SpawnOnInstance(scene, vgdl_class, instance):
    '''
    TESTEVAL: Works
    Creates an instance of the vgdl_class at the position of a
    specified instance
    '''
    new_instance = vgdl_class(instance.position, instance.orientation)
    scene.add_instance(new_instance)

def Spawn(scene, vgdl_class, instance):
    '''
    TESTEVAL: Works
    Creates an instance of the vgdl_class at the position of a
    specified instance
    '''
    new_instance = vgdl_class(instance.position, instance.orientation)
    scene.add_instance(new_instance)

@effect(VGDLClass, VGDLCollection)
def SpawnOnClass(scene, vgdl_class, vgdl_collection):
    '''
    TESTEVAL: Works
    Randomly creates an instance of the vgdl_class at an instance of the collection'''
    # Need some way of knowing when a function is a 1->Many mapping
    instance = choice(vgdl_collection)
    new_instance = vgdl_class(instance.position, instance.orientation)
    scene.add_instance(new_instance)
    # scene.add_instance_from_class(vgdl_class, instance.position, instance.orientation)


@effect(VGDLClass, Vector, Vector, Number)
def SpawnAtLocation(scene, vgdl_class, top_left, bottom_right, orientation):
    '''
    Randomly creates an instance of the vgdl_class at the specified orientation in the bounding rectangle,
    which is given by the tuples (left, top) and (right, bottom) To spawn at a specific position, just make the
    two points the same.
    '''
    x_position = uniform(top_left[0], bottom_right[0])
    y_position = uniform(bottom_right[1], top_left[1])
    new_instance = vgdl_class((x_position, y_position), orientation)
    scene.add_instance(new_instance)


@effect(VGDLObject, String)
def SwapActionSet(scene, instance, component_name):
    '''
    TESTEVAL: Works
    Swaps a game object's action set with another action set.
    '''
    component = scene.lexicon.components['actionset'][component_name]
    component = component()
    for action_set in list(instance.controller.actionsets):
        instance.remove(action_set)
    instance.add(component)


@effect()
def Nothing(scene):
    '''
    TESTEVAL: Works
    Does nothing.
    '''
    return


@effect(VGDLObject)
def Debug(scene, instance):
    '''
    TESTEVAL: Works
    Prints a statement to the user.
    '''
    # print 'condition resulted in True'
    logging.info("Obj Loc: {}".format(instance.position))


@effect(VGDLObject, Number)
def Freeze(scene, instance, grid_size):
    '''
    TESTEVAL: Works
    Necessary for grid-like physics. Sets game object's velocity
    to near zero and snaps it to a specified pixel grid.
    '''
    instance.body.velocity = (1e-10, 1e-10)
    instance.last_move_was_grid = False
    instance.position = snap_to_grid(instance.position, grid_size)


def snap_to_grid(pos, num):
    '''
    TESTEVAL: Works
    Snaps an object to a specified pixel grid.
    '''
    return (round(1.0 * pos[0] / num) * num, round(1.0 * pos[1] / num) * num)


@effect(VGDLObject, Number)
def ChangeOrientation(scene, instance, degrees):
    '''
    Changes an instance's orientation by a number of degrees
    '''
    instance.orientation = (instance.orientation + degrees) % 360


@effect(VGDLObject, VGDLCollection)
def ChangeOrientationAccordingToOtherOrientation(scene, instance, vgdl_collection):
    '''
    Changes an instance's orientation by a number of degrees
    '''
    closest_item = choice(vgdl_collection)
    curr_d = instance.position.get_distance(closest_item.position)
    for item in vgdl_collection:
        if item.position == instance.position:
            closest_item = item
    instance.orientation = closest_item.orientation

@effect(VGDLObject, VGDLClass)
def NoisySpawnWithin(scene, instance, vgdl_class):
    bb = instance.shape.bb
    x = uniform(bb.left, bb.right)
    y = uniform(bb.top, bb.bottom)

    new_instance = vgdl_class((x, y), instance.orientation)
    scene.add_instance(new_instance)

@effect()
def LossOfLife(scene):
    '''
    TESTEVAL: Pending
    -----
    TODO: Do we want to track the number of lives in the scene. If we do, then we need
    should decrease the number of lives in the scene.
    '''
    return

@effect(VGDLObject, Number)
def Reward(scene, reward):
    '''
    TESTEVAL: Pending
    '''
    return
