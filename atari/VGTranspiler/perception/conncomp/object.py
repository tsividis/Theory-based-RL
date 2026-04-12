"""
object.py
----------
An object for managing found shapes through tracking of shapes in image sequence.

NOTE: add an extrapolate function that return the object at a certain timestep.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter, defaultdict
import colorsys
import itertools

# Third party
from absl import app
from absl import logging
from absl import flags
import copy
from copy import deepcopy
import cv2
import ipdb
from IPython import embed
import matplotlib
import math

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pickle

# Local
from perception.conncomp.image_processing import (
    convert_xy,
    process_contour,
    display,
    fill_percentage,
    get_roi,
    contains,
    overlap,
    find_building_blocks,
)
from perception.conncomp.utils import truncate
FLAGS = flags.FLAGS

#####################
#                   #
#   Generic Object  #
#                   #
#####################

GENERIC_OBJECT = {
     "age": 0,
     "walking_direction": None,
     "orientation": 0.0,
     "existence_flag": None,
     "moved": False,
     "color": (0.0, 0.0, 0.0),
     "area_anomaly": False,
     "deceleration": np.array([0.0, 0.0]),
     "max_velocity": np.array([0.0, 0.0]),
     "mean_velocity": np.array([0.0, 0.0]),
     "enough_evidence_to_extrapolate_in_collision": False,
 }

#####################
#                   #
#       Object      #
#                   #
#####################


class Object(object):
    """
    Shape objects identified in image.

    Attributes:
        id (int): object id.
        creation_timestep (int): timestep of object creation.
        masked_image_segment (ndarray): 3D array with masked segmented image of object, everything else is black.
        bounding_box (ndarray): 1d array with coordinated of bounding box that contains object.
        centroid (ndarray): 1D array with centroid's position.
        velocity (ndarray): 1D array with X-axis and Y-axis velocity.
        moments (ndarray): dict that contain all of the masked segmented image's moments.
        history (list): contains previous observations of object.
        steps_not_seen (int): counter with number of steps that object was not seen in frame.
        last_seen_timestep (int): contains timestep in which object was seen for the last time.

    """

    def __init__(
        self, object_id, creation_timestep, reparsed, background_color=(0, 0, 0)
    ):
        # Adjustable parameters
        # TODO move this to tracker.
        # -----
        self.bounds_std = 7
        self.movement_epsilon = 2 # TODO(JP): consider setting to 1.
        self.match_config = {
            "hu": {"active": False, "required_frames": 50, "no_std": 50,},
            "disappearing": {"active": False, "required_frames": 25, "no_std": 50,},
            "shape": {"active": False, "required_frames": 5, "no_std": 25,},
            "area": {"active": True, "required_frames": 5, "no_std": 15,},
            "velocity": {"active": True, "required_frames": 3, "no_std": 50,},
        }

        # Object Attributes
        # -----
        self.id = object_id
        self.class_id = "999" # HACK(JP): Link this to a hyperparameters somewhere
        self.subclass = "999.999"  # TODO: might be deprecated.
        self.timestep = creation_timestep
        self.creation_timestep = creation_timestep
        self.reparsed = reparsed
        self.background_color = background_color
        self.masked_image_segment = None
        self.bounding_box = None
        self.centroid = None
        self.velocity = np.zeros(2)
        self.acceleration = np.zeros(2)
        self.interpretable_velocity = np.zeros(2)
        self.mean_velocity = np.zeros(2)
        self.velocity_history = []
        self.moments = None
        self.hu_moments = None
        self.width = None
        self.height = None
        self.predicted_centroid = None
        self.last_seen_timestep = creation_timestep
        self.steps_since_last_seen = 0
        self.moves = False
        self.move_along_x = False
        self.move_along_y = False
        self.last_velocity = np.zeros(2)
        self.centroid_delta = np.zeros(2)
        self.sprite_features = None
        self.sprite_within_bounding_box = None
        self.grayscale_sprite_within_bounding_box = None
        self.sprite_hash = None  # features
        self.sprite_counter = Counter()
        self.color_sprite_counter = Counter()
        self.grayscale_sprite_counter = Counter()
        self.sprite_set = set()
        self.sprite = None
        self.history = []
        self.views = []
        self.area_views = []
        self.breakdown = False
        self.bblock_to_id = {}
        self.breakdown_cache = defaultdict(dict)
        self.last_move_timestep = creation_timestep
        self.steps_since_last_moved = 0
        self.counter_steps_since_last_moved = Counter()
        self.walking_direction = "RIGHT"
        self.orientation = 0
        self.color = (0.0, 0.0, 0.0)
        self.class_color = (255.0, 255.0, 255.0)
        self.class_age = 0
        self.area_anomaly = False
        self.moving_cooldowns = set()
        self.spawn_location = np.zeros(2)
        self.adjusted_spawn_location = np.zeros(2)
        self.enough_evidence_to_extrapolate_in_collision = False

        self.decelerations_x = []
        self.decelerations_y = []

        self.max_velocity_x = 0.0
        self.max_velocity_y = 0.0

        self.views_mean = 0
        self.views_std = 0
        self.area_inliers = []
        self.mean_area = 0
        self.std_area = 0

        # NOTE: used for debugging
        self.valid_match = True
        self.edge_case_color = 0


    # Public
    # --------------------

    def update(self, timestep, masked_image_segment, image):
        """Update with masked_image_segment (shape) that matched object.

        Args:
            masked_image_segment (ndarray): 2D array with object painted in white
                everything else black.
            timestep (int): update timestep.
        """
        self.timestep = timestep

        self.update_shape(self.timestep, masked_image_segment)
        self.last_seen_timestep = self.timestep
        self._update_sprite(image)
        self._update_color()
        self._update_breakdown(image)
        self._update_sprite_counters()
        self._update_view()
        self._update_coordinate_system()
        self._update_movement_along_axis()

    def update_shape(self, timestep, masked_image_segment):
        """Update shape related features.

        Args:
            masked_image_segment (ndarray): 2D array with object painted in white
                everything else black.
        """
        self.timestep = timestep
        self._update_masked_image_segment(masked_image_segment)
        self.steps_since_last_seen = self.timestep - self.last_seen_timestep
        self._update_moments()
        self._update_bounding_box()
        self._update_centroid()
        self._update_predicted_centroid()
        self._update_sprite_features()
        self._update_velocity()

    def update_class_info(self, class_object):
        """Update relevant class information in object.
        """
        self.class_id = class_object.id
        self.class_object = class_object
        self.moving_cooldowns = class_object.moving_cooldowns
        self.class_color = class_object.most_common_color
        self.subclass = class_object.get_subclass(self.sprite_hash)
        if self.class_id != '999': # HACK(JP): Link this to a hyperparameters somewhere
            self.class_age += 1

    def copy(self, masked_image_segment=True, views=True):
        """Generate a lightweight copy of the object.

        Compute a lightway copy of only the essential things to know where we would
        end up in case of updating. Enough that we can create a view.

        Returns:
            Object: a lightweight copy of Object.

        -----
        NOTE: for now I'm passing a bunch of things that might not be necessary
        # they are really light weight stuff
        """

        attributes = [
            "height",
            "bounding_box",
            "hu_moments",
            "width",
            "centroid",
            "steps_since_last_seen",
            "steps_since_last_moved",
            "last_velocity",
            "last_seen_timestep",
            "velocity",
            "move_along_x",
            "move_along_y",
            "masked_image_segment",  # NOTE: big
            "background_color",
            "class_id",
            "color",
            "views",  # NOTE: big
        ]

        copy = Object(self.id, self.creation_timestep, self.reparsed)
        for attr in attributes:
            if attr == "masked_image_segment" and masked_image_segment:
                setattr(copy, attr, deepcopy(getattr(self, attr)))
            elif attr == "views" and views:
                setattr(copy, attr, deepcopy(getattr(self, attr)[-2:]))
            else:
                setattr(copy, attr, deepcopy(getattr(self, attr)))

        # TODO: manage views independently; So that we don't pass everything.
        # last_view = self.views[-1]
        # copy.views = last_view.reshape(1, len(last_view))
        return copy

    def simulate_update(self, matched_object):
        """
        Create an objects that could be the potential next step for this object and
        use that to evaluate match.

        Args:
            matched_object (Object): closests match in new frame.

        Returns:
            Object: updated version of current object given new information.
        """
        tmp = self.copy(masked_image_segment=False)
        tmp.update_shape(
            matched_object.creation_timestep, matched_object.masked_image_segment
        )
        tmp._update_view()
        return tmp

    def verify_match(self, obj, verbose=False):
        """
        Check a series of constraints.
        1. object had an irregular change in terms of one dimension.
        2. Object broke one of the strong inferred assumptions (appearing disappearing and moving axis.)
        - We need at least 2 views of the object to compute STD and mean....

        -----
        TODO: There might be a more clever way to write this block.
        TODO: write a function that streamlines feature verification.
        TODO: Make this an object or script of functions.
        TODO(JP): change name features_within_bounds -> features_out_of_bounds
        """
        def log_error(feature_name, obj_id, num_frames, lower_bound, upper_bound, value, verbose):
            if not verbose:
                return
            logging.debug("")
            logging.debug("{} changed: {}".format(feature_name, obj_id))
            logging.debug("Number of frames: {}".format(num_frames))
            logging.debug("[{} , {}]".format(lower_bound,upper_bound))
            logging.debug("Value: {}".format(value))

        # do match verification
        if len(self.views) >= 2:
            # compute bounds on dimensions
            mean = self.views_mean
            std = self.views_std

            # specific to area anomaly
            area_inliers = self.area_inliers
            mean_area = self.mean_area
            std_area = self.std_area

            # compute bounds
            upper_bound = mean + (std * self.bounds_std)
            lower_bound = mean - (std * self.bounds_std)
            # check that value is withing upper and lower bound.
            features_within_bounds = upper_bound < obj.views[-1]
            features_within_bounds |= lower_bound > obj.views[-1]

            # velocity
            # ------
            # depending on the number of views is the validations I do
            if (
                len(self.views) >= self.match_config["velocity"]["required_frames"]
                and self.match_config["velocity"]["active"]
            ):

                # check if object moved at least along one of the axis.
                if self.move_along_x or self.move_along_y:

                    if (
                        np.any(features_within_bounds[2])
                        and abs(obj.centroid_delta[0]) >= 1
                    ):
                        log_error("Velocity X-axis", self.id,len(self.views), lower_bound[2], upper_bound[2], obj.views[-1][2], verbose)
                        self.valid_match = False
                        return False

                    if (
                        np.any(features_within_bounds[3])
                        and abs(obj.centroid_delta[1]) >= 1
                    ):
                        log_error("Velocity Y-axis", self.id,len(self.views), lower_bound[3], upper_bound[3], obj.views[-1][3], verbose)
                        self.valid_match = False
                        return False

            # shape
            # ------
            if (
                len(self.views) >= self.match_config["shape"]["required_frames"]
                and self.match_config["shape"]["active"]
            ):

                shape_flag = True
                if not np.any(std[5:7]):
                    shape_flag = len(self.views) >= self.match_config["shape"]["no_std"]

                if np.any(features_within_bounds[5:7]) and shape_flag:
                    log_error("Shape", self.id, len(self.views), lower_bound[5:7], upper_bound[5:7], obj.views[-1][5:7], verbose)
                    self.valid_match = False
                    return False

            if (
                len(self.views) >= self.match_config["hu"]["required_frames"]
                and self.match_config["hu"]["active"]
            ):

                shape_flag = True
                if not np.any(std[5:7]):
                    shape_flag = len(self.views) >= self.match_config["shape"]["no_std"]

                # HU-MOMENTS
                if np.any(features_within_bounds[:6]) and shape_flag:
                    log_error("Hu-moments", self.id, len(self.views), lower_bound[:6], upper_bound[:6], obj.views[-1][:6], verbose)
                    self.valid_match = False
                    return False

            if (
                len(area_inliers) >= self.match_config["area"]["required_frames"]
                and self.match_config["area"]["active"]
            ):
                # self.area_anomaly = False
                # area_flag = True
                # if not np.any(std[16]):
                #     area_flag = len(self.views) >= self.match_config["area"]["no_std"]

                # # Area
                # if np.any(features_within_bounds[16]) and area_flag:
                #     log_error("Area", self.id, len(self.views), lower_bound[16], upper_bound[16], obj.views[-1][16], verbose)
                #     self.area_anomaly = True

                occlusion_upper_bound = mean_area + (std_area * 2)
                occlusion_lower_bound = mean_area - (std_area * 2)
                occlusion_features_out_of_bounds = occlusion_upper_bound < obj.views[-1][16]
                occlusion_features_out_of_bounds |= occlusion_lower_bound > obj.views[-1][16]
                # occlusion_features_out_of_bounds = occlusion_lower_bound > obj.views[-1]

                self.area_anomaly = False
                area_flag = True
                if not np.any(std[16]):
                    area_flag = len(self.views) >= self.match_config["area"]["no_std"]

                # Area
                if occlusion_features_out_of_bounds and area_flag:
                    # log_error("Area", self.id, len(self.views), occlusion_lower_bound[16], occlusion_upper_bound[16], obj.views[-1][16], verbose)
                    if self.area_views[-1][0] != False:
                        self.area_views[-1][0] = False
                        self.area_inliers = self.area_inliers[:-1]
                        self.mean_area = self.old_mean_area
                        self.std_area = self.old_std_area
                        self.area_anomaly = True

            # disappearing
            # ------
            if (
                len(self.views) >= self.match_config["disappearing"]["required_frames"]
                and self.match_config["disappearing"]["active"]
            ):

                disappear_flag = True
                if not np.any(std[4]):
                    disappear_flag = (
                        len(self.views) >= self.match_config["disappearing"]["no_std"]
                    )

                if np.any(features_within_bounds[4]) and disappear_flag:
                    log_error("Steps_since_last_seen", self.id, len(self.views), lower_bound[4], upper_bound[4], obj.views[-1][4], verbose)
                    self.valid_match = False
                    return False

        self.valid_match = True
        return True

    def clear_memory(self):
        """Manually clear memory of attributes that have high memory usage.
        """
        self.masked_image_segment = None
        self.breakdown_cache = {}
        self.views = []
        self.area_views = []
        self.sprite = None
        self.sprite_within_bounding_box = None
        self.grayscale_sprite_within_bounding_box = None

    # Gets
    # -----
    def get_set_steps_since_last_moved(self):
        """Return all possible moving cooldown values. """
        return set(self.counter_steps_since_last_moved)

    def get_steps_since_last_moved(self):
        """Return all possible moving cooldown values. """
        return self.steps_since_last_moved if self.moved else None

    def get_building_blocks(self, object_id, image, old=False):
        """Get object's building blocks info dicts.

        Args:
            object_id (int): starting object id for building blocks.
            image (ndarray): 3D array that contains image of current game frame.
            old (bool, optional): indicates whether we are calling it for the old
                trajectory creation. Defaults to False.

        Returns:
            dict: dict that contains info dicts for building blocks.
            int: updated starting object id for building blocks.
        -----
        TODO: move to a separate script.
        """
        sprites = []

        # return cached building blocks
        if self.breakdown_cache["old"] and old:
            return self.breakdown_cache["old"], object_id, sprites
        if self.breakdown_cache["new"] and not old:
            return self.breakdown_cache["new"], object_id, sprites

        # compute building blocks
        # -----
        bblocks_info_dict = {}
        building_blocks = find_building_blocks(
            self.sprite_within_bounding_box, self.color
        )

        # DEBUG
        # display(self.masked_image_segment)
        for bb in building_blocks:
            # create empty canvas
            img = np.zeros_like(self.masked_image_segment, dtype=np.float64)

            # offset bb to original image coordinates
            offset_x = self.bounding_box[0]
            offset_y = self.bounding_box[1]
            new_bb = (bb[0] + offset_x, bb[1] + offset_y, bb[2], bb[3])

            # draw building block white rectangle
            bblock_image_segment = cv2.rectangle(
                img,
                (new_bb[:2]),
                (new_bb[0] + new_bb[2], new_bb[1] + new_bb[3]),
                (255, 255, 255),
                -1,
            )

            # DEBUG
            # display(part_image_segment)

            # Generate copy and update object info.
            # -----
            obj = self.copy()
            obj.update(self.timestep, bblock_image_segment, image)

            # store id associated to bblock
            key = obj.adjusted_bounding_box
            if key not in self.bblock_to_id.keys():
                self.bblock_to_id[key] = object_id
            obj.id = object_id
            obj.class_id = str(object_id)
            obj.subclass = "{}.".format(object_id)
            object_id += 1

            if old:
                bblocks_info_dict[self.bblock_to_id[key]] = obj.get_info_dict()
                self.breakdown_cache["old"] = bblocks_info_dict
            else:
                bblocks_info_dict[self.bblock_to_id[key]] = obj.get_new_info_dict()
                self.breakdown_cache["new"] = bblocks_info_dict

            sprites.append(obj.get_sprite())

        return bblocks_info_dict, object_id, sprites

    def get_most_common_sprite(self):
        """Get most common sprite in object.
        """
        return self.color_sprite_counter.most_common(1)[0][0]

    def get_sprite_counter(self):
        """Get color sprite counter.
        """
        return self.color_sprite_counter

    def get_class_id(self):
        """Get class or subclass id depending on the size of the object.
        DEPRECATED.
        """
        MIN_AREA = 2
        area = self.bounding_box[2] * self.bounding_box[3]
        width, height = self.masked_image_segment.shape[:2]
        flag = (area * 1.0) / (width * height) * 100.0 < MIN_AREA
        class_id = self.class_id  # if flag else self.subclass
        return class_id

    def get_feature_vector(self, predicted=False):
        """Get feature vector that describes object for kdtree construction.

        Args:
            timestep (int): timestep where embedding will be compared.
            predicted (bool, optional): Use predicted centroid in embedding. Defaults False.

        Returns:
            int: object id
            ndarray: 1D array with object's features.
                - hu_momentum[0:7], centroid[7:9], steps_not_seen[9], width[10], height[11]
        """
        feature_vector = np.hstack(
            (
                # position
                self.centroid[0],  # pos: 0
                self.centroid[1],  # pos: 1
                self.velocity[0],  # pos: 2
                self.velocity[1],  # pos: 3
                # disappearing
                self.steps_since_last_seen,  # pos: 4
                # shape
                self.width,  # pos: 5
                self.height,  # pos: 6
                self.color,  # pos: 7-9
                self.hu_moments[:6],  # pos: 10-15
                self.width * self.height,  # area
            )
        )
        return self.id, feature_vector

    def get_shape_features(self):
        """Get shape related features.
        """
        shape_feature_vector = np.hstack(
            (
                self.width,  # pos: 0
                self.height,  # pos: 1
                self.color,  # pos: 2-4
                self.hu_moments[:6],  # pos: 5-10
                self.width * self.height,
            )
        )
        self.shape_feature_vector = shape_feature_vector
        return shape_feature_vector

    def get_enhanced_features(self):
        """Get enhanced features.

        TODO: add a flag that controls for absolute value of velocity.
        """
        # truncate hu moments
        enhanced_features = np.hstack(
            (
                # position
                self.centroid[0],  # pos: 0
                self.centroid[1],  # pos: 1
                abs(self.velocity[0]),  # pos: 2
                abs(self.velocity[1]),  # pos: 3
                # disappearing
                self.steps_since_last_seen,  # pos: 4
                # shape
                self.width,  # pos: 5
                self.height,  # pos: 6
                self.color,  # pos: 7-9
                self.hu_moments[:6],  # pos: 10-15
                self.width * self.height,  # area
            )
        )
        return enhanced_features

    def get_info_dict(self):
        """get object description.
        """
        info_dict = {
            "id": self.id,
            "centroid": self.centroid,
            "moments": self.moments,
            "hu_moments": self.hu_moments,
            "velocity": self.velocity,
            "bounding_box": self.bounding_box,
            #"segmented_image": self.masked_image_segment,
            #"sprite_within_bounding_box": self.grayscale_sprite,
            "adjusted_centroid": self.adjusted_centroid,
            "adjusted_bounding_box": self.adjusted_bounding_box,
            "class_id": self.get_class_id(),
            "class_color": self.class_color,
            "sprite_hash": tuple(self.get_shape_features()),
            #"shape_mask": np.ones((self.bounding_box[3], self.bounding_box[2])),
            "walking_direction": self.walking_direction,
            "direction": self.walking_direction,
            "orientation": self.orientation,
            "steps_since_last_moved": self.steps_since_last_moved,
            "moved": self.moved,
            "acceleration": self.acceleration,
            "mean_velocity": self.mean_velocity,
            "enough_evidence_to_extrapolate_in_collision": self.enough_evidence_to_extrapolate_in_collision,
            "interpretable_velocity": self.interpretable_velocity,
            'age': self.timestep - self.creation_timestep,
            "area_anomaly": self.area_anomaly,
            "deceleration": np.array([
                np.mean(self.decelerations_x),
                np.mean(self.decelerations_y)]),
            "max_velocity": np.array([self.max_velocity_x, self.max_velocity_y]),
        }
        return info_dict

    def get_sprite(self):
        return self.grayscale_sprite

    def get_new_info_dict(self):
        """get object description.
        -----
        TODO: walking_direction, direction are redundant.
        """
        #
        info_dict = {
            "id": self.id,
            "velocity": self.velocity,
            # "segmented_image": self.masked_image_segment,
            "sprite_within_bounding_box": self.grayscale_sprite,
            "centroid": self.adjusted_centroid,
            "bounding_box": self.adjusted_bounding_box,
            "class_id": self.get_class_id(),
            "class_color": self.class_color,
            "sprite_hash": tuple(self.get_shape_features()),
            "shape_mask": np.ones((self.adjusted_bounding_box[3], self.adjusted_bounding_box[2])),
            "walking_direction": self.walking_direction,
            "direction": self.walking_direction,
            "orientation": self.orientation,
            "steps_since_last_moved": self.steps_since_last_moved,
            "moved": self.moved,
            "acceleration": self.acceleration,
            "mean_velocity": self.mean_velocity,
            "interpretable_velocity": self.interpretable_velocity,
            'age': self.timestep - self.creation_timestep,
            "area_anomaly": self.area_anomaly,
        }
        return info_dict

    # Private
    # --------------------
    def _update_masked_image_segment(self, masked_image_segment):
        """Update masked_image_segment."""
        self.masked_image_segment = masked_image_segment

    def _update_moments(self):
        """Update moments and hu_moments."""
        HU_DECIMALS = 10
        vtruncate = np.vectorize(truncate)
        self.moments = cv2.moments(self.masked_image_segment)
        self.hu_moments = cv2.HuMoments(self.moments)
        self.hu_moments = vtruncate(self.hu_moments.flatten(), HU_DECIMALS)

    def _update_bounding_box(self):
        """Update bounding box."""
        converted_binary = np.uint8(self.masked_image_segment)
        contours, _ = cv2.findContours(
            converted_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        epsilon = 0.01 * cv2.arcLength(contours[0], True)
        contours_poly = cv2.approxPolyDP(contours[0], epsilon, True)
        bbox = cv2.boundingRect(contours_poly)
        self.bounding_box = bbox
        self.width = bbox[2]
        self.height = bbox[3]
        self.area = bbox[2] * bbox[3]

    def _update_centroid(self):
        """Update centroid."""
        centroid_x = math.floor(self.moments["m10"] / self.moments["m00"])
        centroid_y = math.ceil(self.moments["m01"] / self.moments["m00"])
        self.centroid = np.array([centroid_x, centroid_y])
        if all(self.spawn_location == 0): # TODO(JP): Could also use len(self.views) == 0 might be safer.
            self.spawn_location = self.centroid

    def _update_predicted_centroid(self):
        """Update predicted centroid if there is an existing velocity."""
        self.predicted_centroid = (
            self.centroid + self.last_velocity * self.steps_since_last_seen
        )

    def _update_acceleration(self):
        """Update acceleration."""
        self.acceleration = self.last_velocity - self.velocity

        acc_x = abs(self.last_velocity[0]) - abs(self.velocity[0])
        acc_y = abs(self.last_velocity[1]) - abs(self.velocity[1])
        if acc_x < 0.0:
            self.decelerations_x.append(acc_x)
        if acc_y < 0.0:
            self.decelerations_y.append(acc_y)

    def _update_velocity(self):
        """Update velocity."""
        CONSIDER_STEPS = 10
        if len(self.views) == 0 or self.timestep == self.last_seen_timestep:
            return

        self.centroid_delta = self.centroid - self.views[-1][:2]
        self.velocity = self.centroid_delta / float(self.steps_since_last_seen)

        velocity_magnitude_x = abs(self.velocity[0])
        velocity_magnitude_y = abs(self.velocity[1])
        if velocity_magnitude_x > self.max_velocity_x:
            self.max_velocity_x = velocity_magnitude_x
        if velocity_magnitude_y > self.max_velocity_y:
            self.max_velocity_y = velocity_magnitude_y

        self._update_acceleration()
        self.last_velocity = self.velocity
        self.interpretable_velocity = deepcopy(self.velocity)
        self.interpretable_velocity[1] *= -1.
        self._update_movement_direction(self.interpretable_velocity)
        self.velocity_history.append(self.interpretable_velocity)

        # One way to do this is that if there is a sudden change in the
        # direction of velocities then discard them
        velocities = []
        right = self.interpretable_velocity[0] > 0
        up = self.interpretable_velocity[1] > 0
        # TODO(JP):  fix mean velocity.
        for v in self.velocity_history[-CONSIDER_STEPS:]:

            is_zero_x_direction = (v[0] == 0) or (self.interpretable_velocity[0] == 0)
            same_x_direction = (right and v[0] > 0) or (not right and v[0] < 0)

            is_zero_y_direction = (v[1] == 0) or (self.interpretable_velocity[1] == 0)
            same_y_direction = (up and v[1] > 0) or (not up and v[1] < 0)

            if is_zero_x_direction or same_x_direction:
                if is_zero_y_direction or same_y_direction:
                    velocities.append(v)

        #assert len(velocities) > 0, "empty: {} and {}".format(self.velocity_history[-CONSIDER_STEPS:], self.interpretable_velocity)
        if len(velocities) > 0:
            self.mean_velocity = np.mean(velocities, axis=0)

        self.enough_evidence_to_extrapolate_in_collision = False if len(velocities) <= 4 else True


    def _update_movement_along_axis(self):
        """Update indicators of object movement.

        NOTE(JP): SI aliens are "not moving" when movement_epsilon=2. Consider refactorin
            this chunk of code if everything works with movement_epsilon=1.
        """
        # used by object rejection
        self.move_along_x |= abs(self.centroid_delta[0]) >= self.movement_epsilon
        self.move_along_y |= abs(self.centroid_delta[1]) >= self.movement_epsilon
        self.moves |= self.move_along_x or self.move_along_y

        # used by inference
        moved_along_x = abs(self.centroid_delta[0]) >= 1
        moved_along_y = abs(self.centroid_delta[1]) >= 1
        self.moved = moved_along_x or moved_along_y

        aux = self.timestep - self.last_move_timestep - 1
        self.steps_since_last_moved = aux if aux >= 0 else 0
        if self.moved:
            self.counter_steps_since_last_moved[self.steps_since_last_moved] += 1
            self.last_move_timestep = self.timestep

    def _update_sprite(self, image):
        """Update Sprite and history."""
        mask = cv2.inRange(self.masked_image_segment, 255, 255)
        masked_img = cv2.bitwise_and(image, image, mask=mask)
        self.sprite_within_bounding_box = masked_img[
            self.bounding_box[1] : self.bounding_box[1] + self.bounding_box[3],
            self.bounding_box[0] : self.bounding_box[0] + self.bounding_box[2],
        ]
        self.grayscale_sprite = self.masked_image_segment[
            self.bounding_box[1] : self.bounding_box[1] + self.bounding_box[3],
            self.bounding_box[0] : self.bounding_box[0] + self.bounding_box[2],
        ]
        self.sprite_hash = tuple(self.get_shape_features())
        # str(self.sprite_within_bounding_box) + str(self.width) + str(self.height) # BUG: There should only be one place for this
        # why are we transposing?
        # self.sprite_within_bounding_box = self.sprite_within_bounding_box.transpose((1, 0, 2))
        # self.sprite_within_bounding_box = np.flip(self.sprite_within_bounding_box, axis=1)

    def _update_color(self):
        """Update color tuple for object.
        """
        # transform image to 2D array of RGB triplets
        all_rgb_codes = self.sprite_within_bounding_box.reshape(
            -1, self.sprite_within_bounding_box.shape[-1]
        )

        # get unique RGB triplets
        unique_rgbs, counts = np.unique(all_rgb_codes, return_counts=True, axis=0)

        # exit because there is only one color
        if unique_rgbs.shape[0] == 1:
            self.color = tuple(unique_rgbs[np.argmax(counts)])
            return

        # remove background color from choices
        index_to_delete = []
        colors_to_delete = [np.array((0, 0, 0)), np.array(self.background_color)]
        for index, i in enumerate(unique_rgbs):
            index_to_delete += [
                index for c in colors_to_delete if np.all(np.equal(i, c))
            ]
        if index_to_delete:
            unique_rgbs = np.delete(unique_rgbs, np.array(index_to_delete), axis=0)
            counts = np.delete(counts, np.array(index_to_delete))

        # set color for object; verify that at least there is one color left.
        if len(counts):
            self.color = tuple(unique_rgbs[np.argmax(counts)])
        else:
            self.edge_case_color += 1
            pass
            # TODO: check how many times we end up in this scenario.
            # print "WEIRD"

    def _update_sprite_counters(self):
        """Update sprite counters.
        """
        # self.sprite_hash = str(self.sprite_within_bounding_box) + str(self.width) + str(self.height) # BUG: There should only be one place for this
        self.color_sprite_counter[self.sprite_hash] += 1
        self.grayscale_sprite_within_bounding_box = np.max(
            self.sprite_within_bounding_box != 0, axis=2
        ).astype(int)
        self.grayscale_sprite_counter[
            str(self.grayscale_sprite_within_bounding_box)
        ] += 1
        # embed()

    def _update_sprite_features(self):
        """Update Sprite and history.
        TODO: update to use get shape vector.
        TODO: Unify the functions that update sprite counters.
        """
        self.sprite_features = tuple(self.get_shape_features())
        self.sprite_set.add(self.sprite_features)
        self.sprite_counter[self.sprite_features] += 1

    def _update_coordinate_system(self):
        """Switch from OpenCV coordinate system to VGDL coordinate system.
        """
        # HACK(GENERAL: Hard coding - Screen Size)
        img_height, img_width = self.masked_image_segment.shape[:2]
        self.adjusted_centroid = convert_xy(
            *self.centroid, max_x=img_width, max_y=img_height
        )
        if all(self.adjusted_spawn_location == 0):
            self.adjusted_spawn_location = self.adjusted_centroid
        tmp_bounding_box = convert_xy(
            *self.bounding_box[:2], max_x=img_width, max_y=img_height
        )
        self.adjusted_bounding_box = tuple(
            (
                tmp_bounding_box[0],
                tmp_bounding_box[1],
                self.bounding_box[2],
                self.bounding_box[3],
            )
        )

    def _update_breakdown(self, image):
        """Update reinterpretation of image.

        if bounding box is bigger than 2% and is not filled up to 99%

        Args:
            image ([type]): [description]
        """
        MIN_AREA = 3
        MIN_FILL = 90
        area = self.bounding_box[2] * self.bounding_box[3]
        width, height = self.masked_image_segment.shape[:2]
        breakdown = (area * 1.0) / (width * height) * 100.0 > MIN_AREA
        breakdown &= (
            fill_percentage(self.sprite_within_bounding_box, self.color) < MIN_FILL
        )

        # OBJECT BREAKDOWN: ON on
        # -----
        self.breakdown = breakdown and FLAGS.game_name not in ['Freeway']

    def _update_means_and_stds(self, new_view):

        def get_updated_mean(old_mean, n, new_value):
            return (1.0 / (n + 1)) * (n * old_mean + new_value)

        def get_updated_std(old_std, n, new_value, new_mean):
            if n == 0:
                if type(new_value) == np.ndarray:
                    return np.zeros((new_value.shape))
                else:
                    return 0
            old_var = old_std ** 2
            new_var = (n) / (n + 1.0) * old_var + (1.0 / n) * ((new_value - new_mean) ** 2)
            return np.power(new_var, 0.5)

        # Update view mean and std
        n = len(self.views)
        self.views_mean = get_updated_mean(self.views_mean, n, new_view)
        self.views_std = get_updated_std(self.views_std, n, new_view, self.views_mean)

        # Update area_inliers mean and std
        n = len(self.area_inliers)
        self.old_mean_area = self.mean_area
        self.old_std_area = self.std_area
        self.mean_area = get_updated_mean(self.mean_area, n, new_view[16])
        self.std_area = get_updated_std(self.std_area, n, new_view[16], self.mean_area)

    def _update_view(self):
        """update view."""
        new_view = self.get_enhanced_features()
        self._update_means_and_stds(new_view)
        self.views.append(new_view)
        self.area_views.append([True, new_view[16]])
        self.area_inliers.append(new_view[16])

    def _update_movement_direction(self, v):
        """Update moving direction.
        """
        velocity = copy.deepcopy(v)
        idx = np.argmax([abs(velocity[0]), abs(velocity[1])])
        no_idx = 0 if idx == 1 else 1
        velocity[no_idx] = 0.

        if idx == 0 and velocity[0] > 0:
            self.direction = "RIGHT"
            self.walking_direction = "RIGHT"
            self.orientation = 0
        elif idx == 0 and velocity[0] < 0:
            self.direction = "LEFT"
            self.walking_direction = "LEFT"
            self.orientation = 180
        # NOTE(JP): vertical direction is flipped because of OpenCV coordinate system.
        elif idx == 1 and velocity[1] > 0:
            self.direction = "UP"
            self.walking_direction = "UP"
            self.orientation = 270
        elif idx == 1 and velocity[1] < 0:
            self.direction = "DOWN"
            self.walking_direction = "DOWN"
            self.orientation = 90
        else:
            self.direction = "NONE"
            self.walking_direction = "NONE"
            self.orientation = None


    # Utility
    # -----
    def show(self, name="masked_image_segment"):
        """Display masked segmented image."""
        images = {
            "masked_image_segment": self.masked_image_segment,
            "sprite": self.sprite_within_bounding_box,
        }
        cv2.imshow("obj_id-{}".format(self.id), images[name])
        if cv2.waitKey(0) & 0xFF == ord("q"):
            cv2.destroyAllWindows()

    def __repr__(self):
        """Print information.
        """
        msg = """
        <Object>
        id:{},
        class: {},
        creation_timestep:{},
        centroid:{},
        velocity:{},
        bounding_box:{},
        predicted_centroid:{},
        last_seen_timestep: {},
        number of views: {},
        counter_steps_since_last_moved: {},
        moving cooldown: {},
        spawn location: {},
        """.format(
            self.id,
            self.class_id,
            self.creation_timestep,
            self.centroid,
            self.velocity,
            self.bounding_box,
            self.predicted_centroid,
            self.last_seen_timestep,
            len(self.views),
            self.counter_steps_since_last_moved.most_common(),
            self.moving_cooldowns,
            self.spawn_location,
        )
        return msg


def main():
    masked_segment = pickle.load(open("masked_segment.p", "rb"))
    obj = Object(object_id=1, creation_timestep=0, reparsed=False)

    # update object
    obj.update(masked_segment, 1)
    obj.update(masked_segment, 2)
    obj.update(masked_segment, 3)
    obj.update(masked_segment, 4)
    ipdb.set_trace()


if __name__ == "__main__":
    main()
