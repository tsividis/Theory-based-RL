"""
Merge RAM and Perception trajectories.

Augment perception trajectory with RAM.

We want to keep the 2 modules: perception and RAM isolated so that we can experiment
with and without the information at any point in the future.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library

# Third Party
from absl import flags
from absl import logging

from copy import deepcopy
import numpy as np
import pygame

# Local
from atari.trajectory.object import Object
from perception.conncomp.image_processing import create_segmented_image

FLAGS = flags.FLAGS
MIN_INTERSECTION_PERCENTAGE = 0.15

# At least 60% of the perception object must be inside the ram's bounding box
# to consider it as a part of the ram object.
INTERSECTION_THRESHOLD_PERCEPTION_INSIDE_RAM = 0.6


def merge_steps(obs, ram, sprite_cache, composite_objects):
    """
    TODO: Make sure that the object ids don't collide.
    """

    # No RAM
    # ----
    # If the ram state is empty then return perception step.
    # NOTE(JP): Think about a clearer way to do this.
    if not ram:
        return obs

    # 1. Create segmented frames
    obs_frame = create_segmented_frame_from_step(obs, sprite_cache)
    # display(obs_frame)
    ram_frame = create_segmented_frame_from_step(ram, sprite_cache)
    # display(ram_frame)

    height, width = obs["height"], obs["width"]

    # Filter out the ones that don't have an evident match on the counterpart. We decide
    # that something has a match if the interesection of the pixels used of an object
    # intersects % with the fully segmented image from the other state.

    # Include everything from perception except the things we want to omit.
    # Don't include the objects that have a matching counterpart.
    # i.e. bricks in breakout
    objects_from_preception_with_a_match = []

    for obj_id, obj in obs["objects"].iteritems():
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        segmented_image = create_segmented_image(bb, sprite, height, width)
        percentage = intersection_percentage(segmented_image, ram_frame)
        if MIN_INTERSECTION_PERCENTAGE <= percentage:
            objects_from_preception_with_a_match.append(obj_id)
        #     logging.info("[OBS] Object with a match. Object id: {} Intersection %: {} < {}".format(
        #         obj_id, percentage, MIN_INTERSECTION_PERCENTAGE)
        #     )
        # print "Object id: {}".format(obj_id)
        # print percentage

    # From RAM include everything except the things we want to avoid.
    # we want to avoid painting the objects that don't have a matching counter part.
    # i.e. ball in breakout
    objects_from_ram_without_a_match = []

    for obj_id, obj in ram["objects"].iteritems():
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        segmented_image = create_segmented_image(bb, sprite, height, width)
        percentage = intersection_percentage(segmented_image, obs_frame)
        if percentage <= MIN_INTERSECTION_PERCENTAGE:
            objects_from_ram_without_a_match.append(obj_id)
            # logging.info("[RAM] Object without a match. Object id: {} Intersection %: {} > {}".format(
            #     obj_id, percentage, MIN_INTERSECTION_PERCENTAGE)
            # )

    # get the set of objects id that we will use from perception
    objects_from_perception_to_include = set(obs["objects"].keys())
    objects_from_perception_to_include.difference_update(
        set(objects_from_preception_with_a_match)
    )

    # get the set of objects id that we will use from perception
    objects_from_ram_to_include = set(ram["objects"].keys())
    objects_from_ram_to_include.difference_update(set(objects_from_ram_without_a_match))

    # print "objects_from_preception_with_a_match"
    # print objects_from_preception_with_a_match

    # print"objects_from_ram_without_a_match"
    # print objects_from_ram_without_a_match

    # print "objects_from_perception_to_include"
    # print objects_from_perception_to_include

    # print "objects_from_ram_to_include"
    # print objects_from_ram_to_include

    composite_step = deepcopy(obs)
    composite_step["objects"] = {}
    composite_step["lives"].update(ram["lives"])

    for obj_id, obj in obs["objects"].iteritems():
        if obj_id in objects_from_perception_to_include:
            composite_step["objects"][obj_id] = obj

    for obj_id, obj in ram["objects"].iteritems():
        bb = obj["bounding_box"]
        bounding_box = pygame.Rect(bb[0], bb[1], bb[2], bb[3])
        if obj_id in objects_from_ram_to_include:
            if obj_id not in composite_objects:
                composite_objects[obj_id] = Object(
                    obj_id, obj["class_id"], bounding_box, obj["timestep"]
                )
            else:
                composite_objects[obj_id].update(bounding_box, obj["timestep"])

            # Get the sprite of the perception objects that lie inside of the ram object.
            sprite = get_matched_objects_sprite(obs, obj, sprite_cache, height, width)
            if (sprite > 0).any():
                pass
                # Add the new sprite to the sprite hash
                sprite_hash = composite_objects[obj_id].get_sprite_hash()
                sprite_cache[sprite_hash] = sprite

                # Change the composite object's sprite
                composite_objects[obj_id].set_sprite(sprite)

            obj_info_dict = composite_objects[obj_id].get_info_dict()
            composite_step["objects"][obj_id] = obj_info_dict

    # return obs_class_descriptions
    create_segmented_frame_from_step(composite_step, sprite_cache)
    return composite_step


def get_matched_objects_sprite(perception_objects, ram_object, sprite_cache, h, w):
    """Returns a sprite that considers every perception object that lies inside
    the bounding box of the ram object given.

    Parameters
    ----------
    perception_objects : list
    ram_object : atari Object
    sprite_cache : dict
    """

    def get_segmented_img(obj):
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        return create_segmented_image(bb, sprite, h, w)

    matched_perception_objects = []
    new_image = np.zeros([h, w]) > 0

    for perception_id, perception_object in perception_objects["objects"].iteritems():
        perception_segmented_img = get_segmented_img(perception_object)
        ram_segmented_img = get_segmented_img(ram_object)
        pct = intersection_percentage(perception_segmented_img, ram_segmented_img)
        if pct > INTERSECTION_THRESHOLD_PERCEPTION_INSIDE_RAM:
            matched_perception_objects.append(perception_id)
            new_image |= perception_segmented_img > 1

    x, y, w, h = ram_object["bounding_box"]
    sprite = new_image[y: y + h, x: x + w]

    return sprite * 255


def intersection_percentage(segmented_object, frame):
    """
    Returns the percentage of intersection between an object's sprite and the all
    the sprites drawn in a frame.
    """
    pixels_in_object = np.sum(segmented_object >= 255.0)
    intersection = (segmented_object > 1) & (frame > 1)
    pixels_in_intersection = np.sum(intersection)

    # NOTE(JP): When an object is out side of the 2130 x 160 screen.
    # i.e. the ball in breakout in the ram state.
    if pixels_in_object <= 0:
        return 0.0

    return pixels_in_intersection / float(pixels_in_object)


def create_segmented_frame_from_step(step, sprite_cache):
    height, width = step["height"], step["width"]
    img = np.zeros((height, width), dtype=np.uint8)
    for obj_id, obj in step["objects"].iteritems():
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        segmented_image = create_segmented_image(bb, sprite, height, width)
        img += np.uint8((segmented_image))
    return img
