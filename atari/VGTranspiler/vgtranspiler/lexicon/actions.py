from absl import logging

from IPython import embed
import numpy as np
from pymunk import Vec2d
from math import sin, cos, pi


class _PID:
    """
	proportional-integral-derivative controller
	Used to control the dynamics of motion in a more controlled fashion.
	"""

    def __init__(self, target, Kp=1, Ki=1, Kd=1):
        self.target = target
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd

        self.i = 0
        self.e_prev = 0

    def __call__(self, value, dt=1.0):
        e = self.target - value
        self.i += e * dt
        d = e - self.e_prev

        return e * self.Kp

MULTIPLIER = 1


def Set(attr, value):
    def action(go):
        setattr(go, attr, Vec2d(value) * MULTIPLIER)

    return action


def Move(vx, vy):
    target_vector = Vec2d(vx, vy) * MULTIPLIER

    def action(go):
        impulse_vector = target_vector - (go.body.velocity * 1).rotated(-go.body.angle)
        go.body.apply_impulse_at_local_point(impulse_vector, (0, 0))

    return action

def DevMove(vx, vy):
    """
    Currently receiveing a Force, we want to change this function so that we
    get a scaled (x100) movement displacement.
    """
    target_vector = Vec2d(vx, vy)

    def action(go):
        impulse_vector = go.body.mass * (target_vector - (go.body.velocity).rotated(-go.body.angle))
        go.body.apply_impulse_at_local_point(impulse_vector, (0, 0))

    return action


def SetVelocity(vx, vy):
    def action(go):
        go.body.velocity = (vx, vy)

    return action


def GridMoveNoOrientation(dx, dy):
    def action(go):
        if dx > 0:
            go.direction = "RIGHT"
        elif dx < 0:
            go.direction = "LEFT"
        elif dy > 0:
            go.direction = "UP"
        elif dy < 0:
            go.direction = "DOWN"
        # Temp orientation for grid move to work
        imp = (
            1.0 * dx * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
            1.0 * dy * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
        )

        go.body.apply_impulse_at_local_point(imp)
        # Orientation reset for future, non-movement actions
        go.last_move_was_grid = True

    return action


def GridMove(dx, dy):
    def action(go):
        if dx > 0:
            go.direction = "RIGHT"
            orientation = 0
        elif dx < 0:
            go.direction = "LEFT"
            orientation = 180
        elif dy > 0:
            go.direction = "UP"
            orientation = 90
        elif dy < 0:
            go.direction = "DOWN"
            orientation = 270
        else:
            orientation = go.orientation
        # Temp orientation for grid move to work
        go.orientation = 0
        imp = (
            1.0 * dx * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
            1.0 * dy * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
        )

        go.body.apply_impulse_at_local_point(imp)
        # Orientation reset for future, non-movement actions
        go.orientation = orientation
        go.last_move_was_grid = True

    return action


def Rotate(direction, angle):
    def action(go):
        # NOTE: Because of the Freeze function, the Game Object's
        # 	movement will obey the Pythagorean Theorem and move
        # 	sqrt(step_size**2 + step_size**2) instead of step_size.
        cur_orientation = go.orientation

        if direction == "LEFT":
            cur_orientation += int(angle)

        elif direction == "RIGHT":
            cur_orientation -= int(angle)

        go.orientation = (cur_orientation + 360) % 360

    return action


def ApplyTorque(torque):
    def action(go):
        go.body.angular_velocity += torque

    return action


def ApplyImpulseRelativeToBodyOrientation(direction, step_size):
    def action(go):
        # Impulse is applied relative to orientation, so we
        # 	only use the Y axis.
        dx = step_size
        dy = 0

        # Down corresponds to 'backwards'
        if direction == "DOWN":
            dx *= -1

        imp = (
            1.0 * dx * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
            1.0 * dy * go.scene.fps * go.body.mass / go.scene.physics_updates_per_frame,
        )

        go.body.apply_impulse_at_local_point(imp)
        go.last_move_was_grid = True

    return action


_normal = Vec2d(0, -1)


def _grounded(go):
    shapes = []
    for shape in go.body.shapes:
        for cd in shape.collision_set.itervalues():
            normal_angle = Vec2d(cd.normal).angle
            error = abs((normal_angle - _normal.angle))
            if error <= 0.15:
                shapes.append(shape)
    return shapes


def Jump(iy):
    """Applies impulse if object is grounded"""

    def action(go):
        # This is broken
        if _grounded(go):
            go.body.apply_impulse_at_local_point((0, iy * MULTIPLIER), (0, 0))

    return action


def Walk(speed, force_multiplier=1):
    target_vector = Vec2d(speed, 0) * MULTIPLIER
    pid = _PID(target_vector.x, 2.0)

    def action(go):
        if _grounded(go):
            f = pid(go.body.velocity.x) * force_multiplier
            impulse_vector = Vec2d(f, 0)
            go.body.apply_impulse_at_local_point(impulse_vector, (0, 0))

    return action


def AirWalk(speed, force_multiplier=1):
    target_vector = Vec2d(speed, 0) * MULTIPLIER
    pid = _PID(target_vector.x, 2.0)

    def action(go):
        if not _grounded(go):
            f = pid(go.body.velocity.x) * force_multiplier
            impulse_vector = Vec2d(f, 0)
            go.body.apply_impulse_at_local_point(impulse_vector, (0, 0))

    return action


def Fly(speed, force_multiplier=1):
    """Applies impulse in y-axis, ideal for moving up in top-down games"""
    target_vector = Vec2d(0, speed) * MULTIPLIER
    pid = _PID(target_vector.y, 2.0)

    def action(go):
        f = pid(go.body.velocity.y)
        impulse_vector = Vec2d(0, f) * force_multiplier
        go.body.apply_impulse_at_local_point(impulse_vector, (0, 0))

    return action


def ApplyForce(fx, fy):
    def action(go):
        go.body.apply_force_at_local_point((fx * MULTIPLIER, fy * MULTIPLIER), (0, 0))

    return action


def ApplyImpulse(ix, iy):
    def action(go):
        go.body.apply_impulse_at_local_point((ix * MULTIPLIER, iy * MULTIPLIER), (0, 0))

    return action

def ApplyImpulseLimit(ix, iy, max_vx, max_vy):
    def action(go):
        if ix < 0 or iy < 0:
            # negative velocity
            terminal_velocity_vector = Vec2d(-max_vx, -max_vy) * 100.
            impulse_needed_to_reach_terminal = go.body.mass * (terminal_velocity_vector - (go.body.velocity))
            impulse_x = max(ix, impulse_needed_to_reach_terminal[0])
            impulse_y = max(iy, impulse_needed_to_reach_terminal[1])
        else:
            terminal_velocity_vector = Vec2d(max_vx, max_vy) * 100.
            impulse_needed_to_reach_terminal = go.body.mass * (terminal_velocity_vector - (go.body.velocity))

            impulse_x = min(ix, impulse_needed_to_reach_terminal[0])
            impulse_y = min(iy, impulse_needed_to_reach_terminal[1])

        # Choose the impulse magnitude to be the min between the impulse in the mapping
        # and the impulse that makes the object reach the terminal velocity velocity.
        go.body.apply_impulse_at_local_point((impulse_x * MULTIPLIER, impulse_y * MULTIPLIER), (0, 0))

    return action

def DecelerateX(dx):
    def action(go):
        go.body.apply_impulse_at_local_point((-go.velocity.x * dx, 0), (0, 0))

    return action


def DecelerateY(dy):
    def action(go):
        go.body.apply_impulse_at_local_point((0, -go.velocity.y * dy), (0, 0))

    return action


def SwapActionSet(component_name):
    def action(instance):
        ## grab constructor for the specified component
        component = instance.scene.lexicon.components["actionset"][component_name]
        component = component()
        for action_set in list(instance.controller.actionsets):
            instance.remove(action_set)
        instance.add(component)

    return action


# Note: Tried doing this action on key release for things which GridMove. Works well until the
# 	Bullet hits a wall. Very unclear why. Leaving them here just in case we want to later be
# 	able to GridMove only in some directions.
def Freeze():
    raise Exception(
        "Don't use this unless you're really sure you want to implement GridMoving "
        + "this way! Also never catch this error please, it won't happen unless you use this action."
    )

    def action(go):
        go.velocity = (0, 0)
        go.body.angular_velocity = 0.0

    return action


def Kill():
    def action(go):
        go.scene.remove_instance(go)

    return action


def KillAll(instance):
    def action(go):
        collection = go.scene.collections[instance]
        instances = [i for i in collection]
        for i in instances:
            go.scene.remove_instance(i)

    return action


def PlaceObjectAccordingToOrientation(instance):
    def action(go):
        vgdl_class = go.scene.lexicon.classes[instance]
        orientation = (
            40 * cos(go.orientation * pi / 180),
            40 * sin(go.orientation * pi / 180),
        )
        go.scene.add_instance_from_class(
            vgdl_class, go.position + orientation, go.orientation
        )

    return action


def PlaceOnAllSides(instance):
    def action(go):
        vgdl_class = go.scene.lexicon.classes[instance]

        for angle in (0, 90, 180, 270):
            orientation = 40 * cos(angle * pi / 180), 40 * sin(angle * pi / 180)
            go.scene.add_instance_from_class(
                vgdl_class, go.position + orientation, angle
            )

    return action


def PlaceObject(instance):
    def action(go):
        vgdl_class = go.scene.lexicon.classes[instance]
        if go.direction == "LEFT":
            go.scene.add_instance_from_class(
                vgdl_class, go.position + (-1 * 40, 0), go.orientation
            )
        elif go.direction == "RIGHT":
            go.scene.add_instance_from_class(
                vgdl_class, go.position + (40, 0), go.orientation
            )
        elif go.direction == "DOWN":
            go.scene.add_instance_from_class(
                vgdl_class, go.position + (0, -1 * 40), go.orientation
            )
        elif go.direction == "UP":
            go.scene.add_instance_from_class(
                vgdl_class, go.position + (0, 40), go.orientation
            )

    return action

def PlaceObjectNoOrientationWithDirection(instance, direction, displacement):
    """Action for shooting bullets.

    NOTE(JP): This function is overfitted for placing bullets.
    - It constraints the number of bullets w/direction that can be placed to 1.
    - It places objects with inconsistent orientation and direction.
    """
    def instance_with_property_count(scene, class_name, prop, value):
        counter = 0
        for obj in scene.game_objects:
            if getattr(obj, "name") == class_name:
                counter += 1
            if getattr(obj, "name") == class_name and not hasattr(obj, prop):
                counter += 1
        return counter

    def action(go):
        # NOTE(JP): constrain number of bullets to one.
        if instance_with_property_count(go.scene, instance, "direction", direction) > 0:
            return

        # x_displacement, y_displacement = -1, 22
        x_displacement, y_displacement = displacement

        vgdl_class = go.scene.lexicon.classes[instance]
        if direction == "LEFT":
            go.scene.add_instance_from_class_with_value(
                vgdl_class, go.position + (-1 * displacement, 0), 0, "direction", "LEFT"
            )
        elif direction == "RIGHT":
            go.scene.add_instance_from_class_with_value(
                vgdl_class, go.position + (displacement, 0), 0, "direction", "RIGHT"
            )
        elif direction == "DOWN":
            go.scene.add_instance_from_class_with_value(
                vgdl_class, go.position + (0, -1 * displacement), 0, "direction", "DOWN"
            )
        elif direction == "UP":
            go.scene.add_instance_from_class_with_value(
                vgdl_class, go.position + (x_displacement, y_displacement), 0, "direction", "UP"
            )

    return action


#----------------------------------------#
#  HACK(JP): Hard code shooting action
#----------------------------------------#

# def PlaceObjectNoOrientationWithDirection(instance, direction, displacement):
#     """
#     NOTE(JP)
#     This function is overfitted for placing bullets.
#     - It constraints the number of bullets w/direction that can be placed to 1.
#     - It places objects with inconsistent orientation and direction.
#     """
#     def instance_with_property_count(scene, class_name, prop, value):
#         counter = 0
#         for obj in scene.game_objects:
#             if getattr(obj, "name") == class_name and getattr(obj, prop) == value:
#                 counter += 1
#         return counter

#     def action(go):
#         # NOTE(JP): constrain number of bullets to one.
#         if instance_with_property_count(go.scene, instance, "direction", direction) > 0:
#             return

#         vgdl_class = go.scene.lexicon.classes[instance]
#         if direction == "LEFT":
#             go.scene.add_instance_from_class_with_value(
#                 vgdl_class, go.position + (-1 * displacement, 0), 0, "direction", "LEFT"
#             )
#         elif direction == "RIGHT":
#             go.scene.add_instance_from_class_with_value(
#                 vgdl_class, go.position + (displacement, 0), 0, "direction", "RIGHT"
#             )
#         elif direction == "DOWN":
#             go.scene.add_instance_from_class_with_value(
#                 vgdl_class, go.position + (0, -1 * displacement), 0, "direction", "DOWN"
#             )
#         elif direction == "UP":
#             go.scene.add_instance_from_class_with_value(
#                 vgdl_class, go.position + (0, displacement), 0, "direction", "UP"
#             )
#         elif direction == "0":
#             # HACK (Ajay): ONLY FOR BREAKOUT: direction means coordinate position and displacement means velocity
#             go.scene.add_instance_from_class(
#                 vgdl_class, (0,0)
#             )
#             go.body.velocity = displacement
#     return action


def Debug():
    def func(go):
        logging.info("Action triggered")

    return func


def NoOp():
    def func(go):
        pass

    return func
