"""
trajectory_interpolation.py
----------
Interpolate a trajectory.

NOTE: add an extrapolate function that return the object at a certain timestep.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict
import copy
import math

# Third Party
from absl import app
from absl import flags
from absl import logging
import cv2
from IPython import embed
import numpy as np

#local
from tests.profiling.profile import measure_performance
from utils import simple_copy

#####################
#                   #
#     Functions     #
#                   #
#####################


def generate_trajectories(trajectory, extrapolation_max_steps, interpolation_max_steps, class_descriptions=None, detected_conditions=None):
    """Interpolate and extrapolate trajectory.

    Interpolation:
        When an object goes missing for a few timesteps, blinks out of screen,
        interpolate using the information from the last moment we saw the
        object as well as the next time we saw the object.
    Extrapolation:
        When an object disappears we extrapolate it's position for a N steps.

    Args:
        trajectory (list): state action history.

    Returns:
        list: trajectory with interpolation and extrapolation of objects in missing frames.
    """
    object_to_interpolated_trajectory = defaultdict(list)
    object_to_extrapolated_trajectory = defaultdict(list)
    object_to_interpolated_and_extrapolated_trajectory = defaultdict(list)

    object_to_timesteps = disassemble(trajectory)
    num_episode = extract_current_episode_number(trajectory)
    current_timestep = extract_current_timestep(trajectory)
    height, width = extract_image_size(trajectory)
    screen_size = (height, width)
    # TODO(JP): should we do something like get all the information related to the step.

    for obj_id, object_trajectory in object_to_timesteps.items():

        interpolated_object_trajectory = interpolate(object_trajectory, num_episode, screen_size, max_steps=interpolation_max_steps)
        extrapolation = extrapolate(object_trajectory, num_episode, screen_size, detected_conditions, current_timestep, max_steps=extrapolation_max_steps)

        extrapolated_object_trajectory = object_trajectory + extrapolation
        interpolated_and_extrapolated_object_trajectory = interpolated_object_trajectory + extrapolation

        object_to_interpolated_trajectory[obj_id] = interpolated_object_trajectory
        object_to_extrapolated_trajectory[obj_id] = extrapolated_object_trajectory
        object_to_interpolated_and_extrapolated_trajectory[obj_id] = interpolated_and_extrapolated_object_trajectory

    interpolated_trajectory = assemble(trajectory, object_to_interpolated_trajectory)
    extrapolated_trajectory = assemble(trajectory, object_to_extrapolated_trajectory)
    interpolated_and_extrapolated_trajectory = assemble(trajectory, object_to_interpolated_and_extrapolated_trajectory)

    return interpolated_trajectory, extrapolated_trajectory, interpolated_and_extrapolated_trajectory

def trajectory_interpolation_and_extrapolation(trajectory, class_descriptions=None):
    """Interpolate and extrapolate trajectory.

    Interpolation:
        When an object goes missing for a few timesteps, blinks out of screen,
        interpolate using the information from the last moment we saw the
        object as well as the next time we saw the object.
    Extrapolation:
        When an object disappears we extrapolate it's position for a N steps.

    Args:
        trajectory (list): state action history.

    Returns:
        list: trajectory with interpolation and extrapolation of objects in missing frames.
    """
    object_to_interpolated_trajectory = defaultdict(list)

    object_to_timesteps = disassemble(trajectory)

    for obj_id, object_trajectory in object_to_timesteps.items():
        interpolated_object_trajectory = interpolate(object_trajectory, max_steps=0)
        interpolated_object_trajectory += extrapolate(object_trajectory, max_steps=4)
        object_to_interpolated_trajectory[obj_id] = interpolated_object_trajectory

    interpolated_trajectory = assemble(trajectory, object_to_interpolated_trajectory)

    return interpolated_trajectory


def trajectory_interpolation(trajectory, class_descriptions=None):
    """Interpolate trajectory.

    Interpolation:
        When an object goes missing for a few timesteps, blinks out of screen,
        interpolate using the information from the last moment we saw the
        object as well as the next time we saw the object.

    Args:
        trajectory (list): state action history.

    Returns:
        list: trajectory with interpolation of objects in missing frames.
    """
    object_to_interpolated_trajectory = defaultdict(list)

    object_to_timesteps = disassemble(trajectory)

    for obj_id, object_trajectory in object_to_timesteps.items():
        interpolated_object_trajectory = interpolate(object_trajectory, max_steps=0)
        object_to_interpolated_trajectory[obj_id] = interpolated_object_trajectory

    interpolated_trajectory = assemble(trajectory, object_to_interpolated_trajectory)

    return interpolated_trajectory


def trajectory_extrapolation(trajectory, class_descriptions=None):
    """Interpolate trajectory.

    Interpolation:
        When an object goes missing for a few timesteps, blinks out of screen,
        interpolate using the information from the last moment we saw the
        object as well as the next time we saw the object.

    Args:
        trajectory (list): state action history.

    Returns:
        list: trajectory with interpolation of objects in missing frames.
    """
    object_to_extrapolated_trajectory = defaultdict(list)

    object_to_timesteps = disassemble(trajectory)

    for obj_id, object_trajectory in object_to_timesteps.items():
        extrapolated_object_trajectory = object_trajectory + extrapolate(object_trajectory, max_steps=4)
        object_to_extrapolated_trajectory[obj_id] = extrapolated_object_trajectory

    extrapolated_trajectory = assemble(trajectory, object_to_extrapolated_trajectory)

    return extrapolated_trajectory


def disassemble(trajectory):
    """Tranform to data structure that maps object id to a list of its seen timesteps.
    """
    # id -> [(timestep, obj)...]
    object_to_timesteps = defaultdict(list)

    for i in range(len(trajectory)):
        objects_in_state = trajectory[i]["objects"]
        num_episode = trajectory[i]["num_episode"]
        timestep = trajectory[i]["timestep"]
        for obj_id, obj in objects_in_state.items():
            object_to_timesteps[obj_id].append((timestep, obj, num_episode))

    return object_to_timesteps

def interpolate(object_trajectory, num_episode, screen_size, max_steps=0):
    """Returns timesteps with interpolated object.

    TODO: think about add a constraint so that extrapolation doesn't go beyond the seen timesteps.
    TODO: Should only return interpolated steps?
    """
    # Do not interpolate between episodes when we reach end of episode
    timestep, obj, timestep_episode = object_trajectory[-1]
    if timestep_episode < num_episode:
        return []

    interpolated_trajectory = []
    for i in range(len(object_trajectory) - 1):

        t1, obj1, num_episode = object_trajectory[i]
        t2, obj2, num_episode = object_trajectory[i + 1]

        interpolated_trajectory.append((t1, obj1, num_episode))
        x1, y1, _, _ = obj1["bounding_box"]
        x2, y2, w, h = obj2["bounding_box"]
        #sprite = obj2["sprite_within_bounding_box"]
        img_h, img_w = screen_size

        x1, y1, w, h, x2, y2 = (
            float(x1),
            float(y1),
            float(w),
            float(h),
            float(x2),
            float(y2),
        )

        if t2 - t1 > max_steps:
            continue

        # iterate over the missing timesteps
        for t in range(1, t2 - t1):
            # if t == 1:
            #     logging.info("[START-INTERPOLATION] object: {} timestep: {} centroid: {} bbox: {}".format(
            #         obj1["id"],
            #         t1,
            #         obj1["centroid"],
            #         obj1["bounding_box"]
            #     )
            # )

            step_displacement_x = (x2 - x1) / (t2 - t1)
            step_displacement_y = (y2 - y1) / (t2 - t1)

            interpolated_x = x1 + (step_displacement_x * t)
            interpolated_y = y1 + (step_displacement_y * t)

            interpolated_bbox = [interpolated_x, interpolated_y, w, h]
            interpolated_bbox = tuple(
                map(lambda val: int(round(val)), interpolated_bbox)
            )

            interpolated_centroid = np.array(
                [
                    math.floor(interpolated_bbox[0] + (interpolated_bbox[2] / 2.)),
                    math.floor(interpolated_bbox[1] + (interpolated_bbox[3] / 2.)),
                ]
            )
            interpolated_velocity = [step_displacement_x, -step_displacement_y]

            # [WARNING](): copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
            # object sizes vary in the timesteps we're interpolating)
            new_obj = simple_copy(obj2)
            new_obj["centroid"] = interpolated_centroid
            new_obj["velocity"] = np.array(interpolated_velocity) # TODO
            new_obj["acceleration"] = new_obj["velocity"] - obj1["velocity"]
            # new_obj["acceleration"] =  np.array([0.,0.]) # NOTE(JP): Don't need it
            new_obj["direction"] = calc_movement_direction(interpolated_velocity, interpretable=True)
            new_obj["walking_direction"] = new_obj["direction"] # TODO: not really needed if we take object2.
            new_obj["steps_since_last_moved"] = 0 # TODO: if velocity is being interpolated then it's safer to say it moved at every step.
            new_obj["existence_flag"] = "interpolated"
            new_obj["moved"] = "True"
            new_obj["age"] = obj1["age"] + t
            # NOTE(JP): things we are not updating for the interpolated object.:
                # 'shape_mask': new_shape_mask, # NOTE(JP): Don't need it
                # "mean_velocity": obj["mean_velocity"] * 100.0, # TODO(JP): No way to be calculated safest thing to do is to use obj2 mean velocity.
                # "interpretable_velocity": obj["interpretable_velocity"] * 100.0, # TODO(JP): We could actually calculate this one do we need it? I think we don't need it
                # "area_anomaly": obj["area_anomaly"] # NOTE(JP): no way to know? WE would need to check for occlusion.

            new_obj["bounding_box"] = interpolated_bbox

            # logging.info("[INTERPOLATED] object: {} timestep: {} centroid: {} bbox: {} new bbox: {}".format(
            #         new_obj["id"],
            #         t1 + t,
            #         interpolated_centroid,
            #         interpolated_bbox,
            #         new_interpolated_bbox,
            #     )
            # )


            # save interpolated object for timestep where it wasn't seen
            interpolated_trajectory.append((t1 + t, new_obj, num_episode))

        # if t2 - t1 > 1:
        #     logging.info("[END-INTERPOLATION] object: {} timestep: {} centroid: {} bbox: {}".format(
        #             obj2["id"],
        #             t2,
        #             obj2["centroid"],
        #             obj2["bounding_box"]
        #         )
        #     )
        #     print " ~" * 50

    # add last seen view of object
    if len(object_trajectory) >= 1:
        t, obj, num_episode = object_trajectory[-1]
        interpolated_trajectory.append((t, obj, num_episode))

    return interpolated_trajectory


def object_collided_and_dissapeared(object_trajectory, current_timestep, detected_conditions):
    '''
        This function returns whether the object wasn't perceived in the last step
        and we saw it collided before the disappearance.
    '''
    timestep, obj, timestep_episode = object_trajectory[-1]
    if not 'class_id' in obj:
        return False

    # We haven't seen this object at least in one step
    if timestep < current_timestep:
        # The last time we saw that object it collided with something
        if timestep in detected_conditions:
            for detected_condition in detected_conditions[timestep]:
                if str(obj['class_id']) in detected_condition.classes:
                    return True

    return False


def extrapolate(object_trajectory, num_episode, screen_size, detected_conditions, current_timestep, max_steps, before=False, start=True):
    """Returns timesteps with extrapolated object.
    """
    # Do not extrapolate when we reach end of episode
    timestep, obj, timestep_episode = object_trajectory[-1]
    if timestep_episode < num_episode:
        return []

    extrapolated_trajectory = []

    # The idea is that if an object disapeared after a collision then it
    # doesn't make sense to continue extrapolating.
    if object_collided_and_dissapeared(object_trajectory, current_timestep, detected_conditions):
        return extrapolated_trajectory

    # Extrapolate after end of objects:
    if len(object_trajectory) > 1:
        t1, obj1, _ = object_trajectory[-2]
        t2, obj2, _ = object_trajectory[-1]
        # logging.info("Extrapolate after {} {}".format(obj1['bounding_box'], obj2['bounding_box']))
        x1, y1, _, _ = obj1["bounding_box"]
        x2, y2, w, h = obj2["bounding_box"]
        #sprite = obj2["sprite_within_bounding_box"]
        img_h, img_w = screen_size

        x1, y1, w, h, x2, y2 = (
            float(x1),
            float(y1),
            float(w),
            float(h),
            float(x2),
            float(y2),
        )

        for t in range(1, max_steps):
            # NOTE: may be extrapolated beyond the ends of the screen

            dx = obj2["mean_velocity"][0]
            dy = - obj2["mean_velocity"][1]
            dt = t2 - t1

            extrapolated_x = x2 + (dx * t / dt)
            extrapolated_y = y2 + (dy * t / dt)
            extrapolated_bbox = [extrapolated_x, extrapolated_y, w, h]
            extrapolated_bbox = tuple(
                map(lambda val: int(round(val)), extrapolated_bbox)
            )

            extrapolated_centroid = np.array(
                [
                    math.floor(extrapolated_bbox[0] + (extrapolated_bbox[2] / 2)),
                    math.floor(extrapolated_bbox[1] + (extrapolated_bbox[3] / 2)),
                ]
            )

            # WARNING: copying obj1 because we use width and height parameters of obj1 (may create errors because sometimes
            # object sizes vary in the timesteps we're extrapolating)
            new_obj = simple_copy(obj2)
            new_obj["velocity"] = obj2['mean_velocity']
            new_obj["direction"] = calc_movement_direction(new_obj["velocity"], interpretable=True)
            new_obj['acceleration'] = np.array([0,0])
            new_obj["walking_direction"] = new_obj["direction"]
            new_obj["centroid"] = extrapolated_centroid
            # logging.info("Extrapolate after id: {} i: {} bbox: {}".format(id, i, interpolated_bbox))

            # Verify if extrapolation happens within game screen TODO(ALF) discard left and bottom extrapolations
            #PADDING needs to be consistent with padding on def create_segmented_image
            # HACK(GENERAL: Hard coding - Screen Size)
            # PADDING = 800
            x, y, w, h = extrapolated_bbox

            if (
                y >= 0 - img_h * 0.5
                and y + h <= img_h * 1.5
                and x >= 0 - img_w * 0.5
                and x + w <= img_w * 1.5
            ):
                new_obj["bounding_box"] = extrapolated_bbox
                new_obj["existence_flag"] = "extrapolated"
                new_obj["extrapolation_step"] = t

                extrapolated_trajectory.append((t2 + t, new_obj, num_episode))

            else:
                # logging.debug("Class {} // EXTRAPOLATION OUT OF BOUNDS: x:{} w:{} y:{} h:{}".format(obj1["class_id"], x, w, y, h))
                pass

    return extrapolated_trajectory


def create_segmented_image(bounding_box, sprite, img_w, img_h):
    """DEPRECATED

    Draw cropped image in position specified by bounding box in full size frame.

    What we are actually doing here is adding a padding to the game frame
    in all directions. Then we draw the sprite in the coordinates with the proper
    padding and then we crop the image back to the original size getting
    rid of the paddings.

    Args:
        bounding_box (tuple): bounding box with information about where to draw
            sprite.
        sprite (ndarray): 2D array with image to be drawn.
        img_w (int): width of output image.
        img_h (int): height of output image.

    Returns:
        ndarray: 2D with segmented image.
        tuple: new bounding box
    """
    # HACK(GENERAL: Hard coding - Screen size) PADDING IS IN FUNCTION OF THE SCREEN SIZE
    PADDING = 800

    padded_segmented_image = np.zeros([img_h + 2 * PADDING, img_w + 2 * PADDING])
    x, y, w, h = bounding_box
    drawn_height, drawn_width = sprite.shape
    padded_segmented_image[
        y + PADDING : y + drawn_height + PADDING,
        x + PADDING : x + drawn_width + PADDING
    ] = sprite

    segmented_image = padded_segmented_image[
        PADDING : img_h + PADDING, PADDING : img_w + PADDING
    ]

    if x < 0 and x + w >= 0:
        x = 0
        w -= 0 - x
    if x < img_w and x + w >= img_w:
        w -= x + w - img_w
    if y < 0 and y + h >= 0:
        y = 0
        h -= 0 - y
    if y < img_h and y + h >= img_h:
        h -= y + h - img_h

    in_image = (x >= 0) and (x + w < img_w) and (y >= 0) and (y + h < img_h)
    if not in_image:
        # logging.info("NOT IN IMAGE: {}, img_w: {}, img_h: {}".format(bounding_box, img_w, img_h))
        return None, None

    return segmented_image, (x, y, w, h)


def assemble(trajectory, object_to_interpolated_timesteps):
    """Assemble interpolated trajectory.

    Args:
        trajectory (list): original trajectory.
        object_to_interpolated_timesteps (dict): maps objects to their interpolated trajectory.

    Returns:
        list: list with timesteps of original/interpolated/extrapoletd objects.
    """

    def init_interpolated_trajectory(trajectory):
        interpolated_trajectory = []
        for i, timestep in enumerate(trajectory):
            interpolated_timestep = {
                "width": trajectory[i]["width"],
                "height": trajectory[i]["height"],
                "objects": {},
                "lives": trajectory[i]["lives"],
                "reward": trajectory[i]["reward"],
                "action": trajectory[i]["action"],
                "done": trajectory[i]["done"],
                "timestep": trajectory[i]["timestep"],
                "num_episode": trajectory[i]["num_episode"],
            }
            interpolated_trajectory.append(interpolated_timestep)
        return interpolated_trajectory

    interpolated_trajectory = init_interpolated_trajectory(trajectory)
    minimum_timestep = extract_minimum_timestep(trajectory)

    # object_to_interpolated_timesteps: {id: [(timestep, obj), (timestep, obj)...]}
    for obj_id, object_trajectory in object_to_interpolated_timesteps.items():

        for timestep, obj, _ in object_trajectory:
            # make sure the timestep is within the valid bounds (extrapolation
            # goes beyond the known timesteps)

            timestep = timestep - minimum_timestep
            if timestep >= 0 and timestep < len(interpolated_trajectory):
                interpolated_trajectory[timestep]["objects"][obj_id] = obj

    return interpolated_trajectory


def calc_movement_direction(velocity, interpretable=False):
    """Update moving direction.
    """
    v = copy.deepcopy(velocity)
    idx = np.argmax([abs(v[0]), abs(v[1])])
    no_idx = 0 if idx == 1 else 1
    v[no_idx] = 0.

    if idx == 0 and v[0] > 0:
        direction = "RIGHT"
        orientation = 0
    elif idx == 0 and v[0] < 0:
        direction = "LEFT"
        orientation = 180
    elif idx == 1 and v[1] < 0:
        direction = "DOWN" if interpretable else "UP"
        orientation = 90
    elif idx == 1 and v[1] > 0:
        direction = "UP" if interpretable else "DOWN"
        orientation = 270
    else:
        direction = "NONE"
        orientation = None

    return direction


def extract_current_episode_number(trajectory):
    """Get current episode number.
    """
    return trajectory[-1]["num_episode"]

def extract_current_timestep(trajectory):
    """Get current timestep.
    """
    return trajectory[-1]["timestep"]

def extract_minimum_timestep(trajectory):
    """Get current timestep.
    """
    return trajectory[0]["timestep"]

def extract_image_size(trajectory):
    """Get current episode number.
    """
    return trajectory[-1]["height"], trajectory[-1]["width"]


#####################
#                   #
#        Test       #
#                   #
#####################

"""
How to use
----------
    >>> python perception/conncomp/interpolation.py
"""


def main(argv):
    logging.debug("Missing test")
