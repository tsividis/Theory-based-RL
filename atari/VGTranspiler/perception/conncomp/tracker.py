"""
tracker.py
----------
The objective of this file is manage shape tracking through an atari game. The
perception pipeline takes in an images and returns a dict that contains
the objects identified in the game with their respective properties.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import argparse
from collections import defaultdict, Counter
import copy
from math import copysign, log, exp
import random
import pickle
import os

# Third party
from absl import app
from absl import logging
from absl import flags
import cv2
import gym
import ipdb
from IPython import embed
from pprint import pprint
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import KDTree

# Local
# from inference.action_translator import translate_action # BUG: This translator is wrong.
from perception.utils import collect_video, str2bool
from perception.conncomp.object import Object as _Object
from perception.conncomp.utils import (
    mask_img,
    infer_background,
    open_gif,
    create_gif,
    create_gif_from_files,
    arreq_in_list,
)
from perception.conncomp.image_processing import (
    game_names,
    gif_filename,
    color_parse,
    parse_img,
    create_hue_dictionary,
    color_image,
    draw_color_image,
    convert_xy,
    display
)
from perception.conncomp.class_manager import ClassManager as _ClassManager
from perception.conncomp.object_matcher import ObjectMatcher as _ObjectMatcher
from tests.profiling.profile import measure_performance

#####################
#                   #
#      Tracker      #
#                   #
#####################


class Tracker(object):
    """
    ID and track objects in images.

    Attributes:
        timestep (int): number of images processed.
        relative_centroid_weight (int): scaling factor for centroid weight in feature vector.
        relative_shape (int): scaling factor for shape in feature vector.
        timestep_penalty (int): penalty factor considered when a shape disappears.
        MIN_PIXELS_AFTER_REPARSED (int): threshold for considering reparsed objects as new objects.
        min_pixels (int): threshold for deciding which objects are reparsed bottom-up to ignore color parsing.
        MIN_PIXELS_OBJECT_CREATION (int): number of pixels required to be considered an object.
        trajectory (list): list with info_dicts for each frame.
        ids_in_frame (set): ids observed in current frame.
        background (tuple): inferred background color.
        label_to_hue (ndarray): 1D array that maps labels to hue color value.
        kdtree (obj): data structure that performs efficient distance computations.
        objects (dict): archive of observed objects.
        new_objects (dict): objects observed in current frame that do not exist in archive.
        objects_in_frame (dict): objects in current frame that will be matched with objects in archive.
        distances (ndarray): store seen distances between matched objects.
        feature_vectors (ndarray): store generated feature vectors for objects. TODO: change name, could be confusing.
        game (string): name of game being processed.
        img (ndarray): current frame being processed.
        ----
        color_sprite_counter ():
        grayscale_sprite_counter ():

        NOTE: name change Perception
    """

    def __init__(self, game_name=None):

        # Adjustable parameters
        # -----
        # MATCHING: RELATIVE WEIGHTS
        # NOTE: currently this weights are the ones that are being used to define the threshold on distance.
        self.relative_hu_moments = 1.5
        self.relative_velocity = 0
        self.relative_centroid = 15
        self.relative_shape = 30
        self.relative_timestep_penalty = 4
        self.relative_color = 5
        self.relative_area = 1
        # NOTE: relative weights for internal choosing. Integrate or change name it's confusing.
        self._relative_hu_moments = 5
        self._relative_velocity = 15
        self._relative_centroid = 10
        self._relative_shape = 5
        self._relative_timestep_penalty = 10
        self._relative_color = 5
        self._relative_area = 5

        # MATCH REJECTION
        self.DISTANCE_STDS = 30
        self.LAST_SEEN_CUTOFF = 15
        self.K_VERIFYING_CANDIDATES = 5
        self.MIN_PIXELS_AFTER_REPARSED = 5  # NOTE: SI requires 5 for reparsing bullets. While Freeway works from 20. # Minimum required pixels for reparsing.
        self.MIN_PIXELS_SINGLE_COLOR = 70  # this refers to the min number of pixels required to be processed as a single color connected component.
        self.MIN_PIXELS_OBJECT_CREATION = 1  # Change name: this refers to min number of pixels an required in a connected component to be cosidered an object
        self.VERTICAL_THRESHOLD = 0.035
        self.HORIZONTAL_THRESHOLD = 0.015  # when using for reparsing : breakout max value is 4.5% while carnival and freeway need 7.5%
        self.CLASS_REJECTION_STDS = 4
        self.CLASS_CLOSENESS_STDS = 5
        self.MIN_SPRITE_APPEARANCE_SHARE = .95
        self.MIN_SPRITE_INTERNAL_SHARE = .05

        # REJECTION CRITERION
        self.verify_match_active = False  # DEPRECATED
        self.class_rejection_active = True
        self.object_criterion_active = False  # DEPRECATED

        # General
        # -----
        self.timestep = 1
        self.game = game_name
        self.bblock_next_id = -998
        self.background = None
        self.label_to_hue = create_hue_dictionary()
        self.img = None
        self.ids_in_frame = set()
        self.candidate_objects = {}
        self.new_objects = {}
        self.objects_in_frame = {}
        self.new_trajectory = []
        self.sprite_cache = {}
        self.seen_sprites = set()
        self.imgs_filenames =[]
        # SPRITE COUNTERS
        self.sprite_dict = defaultdict(list)
        self.all_sprites_dict = defaultdict(list)
        self.class_to_id = {}
        self.id_to_class = {}
        self.color_sprite_counter = Counter()
        self.grayscale_sprite_counter = Counter()
        self.hashes_to_sprites = dict()
        self.object_classes = {}

        # MANAGERS - Helpers
        # -----
        self.class_manager = _ClassManager(self)
        self.object_matcher = _ObjectMatcher(self)

        self.outpath_experiment = "experiments/{}/{}/{}/{}/imgs/".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)
        # if not os.path.exists(self.outpath_experiment):
        #     os.makedirs(self.outpath_experiment)

    # Public
    # -------------

    def get_class_descriptions(self):
        return self.class_manager.get_class_descriptions()

    def get_sprite_cache(self):
        return self.sprite_cache

    def set_img(self, img):
        self.img = img

    def step(self, img, reward, done, lives, action, timestep, num_episode):
        """Process single image.

        Identify shapes in image and associate them with seen objects in archive. Update
        seen objects with segmented image of shape in current frame.

        Args:
            img (ndarray): 3D array that contains an image.
            idx (int): image index.
            lives (dict): number of lives for agent in step.
            action (int): action taken in step (gym vocabulary).

        Returns:
            ndarray: 3D array that contains an image.
            str: path to colored image.
        """
        # transform image to label map.
        self.segmented_img, self.background = color_parse(img)

        # create objects to match from shapes identified in frame
        self.objects_in_frame = self._create_objects(self.segmented_img)

        # update candidate objects
        self._update_objects(timestep, done)

        self.class_manager.update()

        # update sprite counters
        self._update_sprite_counters()

        # add step to trajectory trajectory
        step = self._create_step(lives, action, reward, done, timestep, num_episode)

        # NOTE: We need this to use the GUI
        #self.new_trajectory.append(new_step)

        # clear temporal variables.
        self.ids_in_frame = set()

        # cache statistical values
        self.object_matcher.cache_stats()

        self.timestep += 1

        return step

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    def get_agent_object(self):
        """Return agent object from candidate objects.
        """
        if "agent_class" not in self.object_classes:
            # logging.info("Haven't found an agent yet.")
            return None
        agent_class = self.object_classes["agent_class"]
        agent_objects = []
        for _, obj in self.candidate_objects.iteritems():
            if obj.class_id == agent_class:
                agent_objects.append((obj.id, obj.last_seen_timestep))
        agent_tuple = max(agent_objects, key=lambda o:o[1])
        return self.candidate_objects[agent_tuple[0]]


    def show(self, img, name="preview"):
        """Display image; for debugging.
        """
        cv2.imshow(name, img)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            cv2.destroyAllWindows()

    # Sprite counters
    # -----

    def create_sprite_counter(self, converted_trajectory):
        """Create color and grayscale sprite counter.

        TODO: add comments
        TODO: I think this should be handled by object
        """
        color_sprite_counter = Counter()
        grayscale_sprite_counter = Counter()
        hashes_to_sprites = dict()
        for timestep in converted_trajectory:
            for obj_id, obj in timestep["objects"].iteritems():
                # HACK (JP): Fix soon
                if obj_id >= 0:
                    sprite = obj["sprite_within_bounding_box"]
                    sprite_hash = obj["sprite_hash"]
                    if sprite_hash not in hashes_to_sprites:
                        hashes_to_sprites[sprite_hash] = sprite
                    color_sprite_counter[sprite_hash] += 1
                    grayscale_sprite = np.max(sprite != 0, axis=2).astype(int)
                    grayscale_sprite_counter[str(grayscale_sprite)] += 1
        for hsh, count in color_sprite_counter.items():
            hashes_to_sprites[hsh] = (hashes_to_sprites[hsh], count)
        return color_sprite_counter, grayscale_sprite_counter, hashes_to_sprites

    def convert_trajectory(self, trajectory, imgs, lives, actions):
        """DEPRECATED

        TODO: I think this should be handled by object
        """
        # masked_img = mask_img(img, bg, foreground=True)
        new_trajectory = []
        img_height, img_width = imgs[0].shape[:2]
        for img, timestep, lives_dict, action in zip(imgs, trajectory, lives, actions):
            new_timestep = {
                "width": timestep["width"],
                "height": timestep["height"],
                "lives": lives_dict,
                "action": action,
            }
            objects = {}

            for obj_id, obj in timestep["objects"].iteritems():
                new_obj = {}
                new_obj["segmented_image"] = obj["segmented_image"]
                mask = cv2.inRange(obj["segmented_image"], 255, 255)
                masked_img = cv2.bitwise_and(img, img, mask=mask)
                old_bbox = obj["bounding_box"]
                new_obj["bounding_box"] = obj["bounding_box"]
                sprite_within_bounding_box = masked_img[
                    old_bbox[1] : old_bbox[1] + old_bbox[3],
                    old_bbox[0] : old_bbox[0] + old_bbox[2],
                ]
                sprite_within_bounding_box = sprite_within_bounding_box.transpose(
                    (1, 0, 2)
                )
                sprite_within_bounding_box = np.flip(sprite_within_bounding_box, axis=1)
                new_obj["sprite_within_bounding_box"] = sprite_within_bounding_box

                # get image dimensions
                # center centroids and bounding boxes
                old_centroid = obj["centroid"]
                new_obj["centroid"] = convert_xy(
                    *old_centroid, max_x=img_width, max_y=img_height
                )
                new_bbox_coordinates = convert_xy(
                    *old_bbox[:2], max_x=img_width, max_y=img_height
                )

                new_obj["bounding_box"] = tuple(
                    (
                        new_bbox_coordinates[0],
                        new_bbox_coordinates[1],
                        old_bbox[2],
                        old_bbox[3],
                    )
                )
                new_obj["velocity"] = obj["velocity"]
                new_obj["class_id"] = obj["class_id"]
                new_obj["class_color"] = obj["class_color"]

                objects[obj_id] = new_obj
            new_timestep["objects"] = objects
            new_trajectory.append(new_timestep)

        return new_trajectory

    def _update_sprite_counters(self):
        """
        Process candidates in frame and generate sprite counters.
        """
        feature_sprite_counter = Counter()
        for object_id in self.ids_in_frame:
            obj = self.candidate_objects[object_id]
            sprite_hash = obj.sprite_hash
            self.seen_sprites.add(sprite_hash)
            if sprite_hash not in self.hashes_to_sprites:
                self.hashes_to_sprites[sprite_hash] = obj.sprite_within_bounding_box
            self.color_sprite_counter[sprite_hash] += 1
            grayscale_sprite = np.max(
                obj.sprite_within_bounding_box != 0, axis=2
            ).astype(int)
            self.grayscale_sprite_counter[str(grayscale_sprite)] += 1
            feature_sprite_counter += obj.sprite_counter

            # mapping
            if sprite_hash not in self.all_sprites_dict[obj.id]:
                self.all_sprites_dict[obj.id].append(sprite_hash)
            # TODO: if sprite_hash in self.allowable_views[obj.id]:
            self.sprite_dict[obj.id].append(sprite_hash)

            if sprite_hash not in self.class_to_id:
                class_id = len(self.class_to_id)
                self.class_to_id[sprite_hash] = class_id
                self.id_to_class[class_id] = sprite_hash

            # class_id = self.class_to_id[sprite_hash]
            # self.class_views[class_id].append(obj.views[-1])

            # if np.any(obj.velocity):
            #     self.class_moving_views[class_id].append(obj.views[-1])

        self.feature_sprite_counter = feature_sprite_counter

    # Private
    # -------------

    def _create_step(self, lives, action, reward, done, timestep, num_episode):
        """Create step and add to trajectory.

        Args:
            lives (dict): number of lives for agent in step.
            action (int): action taken in step (gym vocabulary).

        Returns:
            dict: dictionary that describes step in trajectory.
            dict: dictionary that describes (new) step in trajectory.
        -----
        TODO: Reduce to a single return step. That implies some work in interpolated
            trajectory downstream.
        """

        # Original version
        # ----------
        # create trajectory step
        candidates_in_step = {}
        for object_id in self.ids_in_frame:

            candidate = self.candidate_objects[object_id]
            if not candidate.breakdown:
                candidates_in_step[object_id] = candidate.get_info_dict()
                # Update sprite hash
                sprite_hash = candidates_in_step[object_id]['sprite_hash']
                if sprite_hash not in self.sprite_cache:
                    self.sprite_cache[sprite_hash] = candidate.get_sprite()
            else:
                subparts, self.bblock_next_id, sprites = self.candidate_objects[
                    object_id
                ].get_building_blocks(self.bblock_next_id, self.img, True)
                candidates_in_step.update(subparts)

                if sprites:
                    for (key, subpart), sprite in zip(subparts.items(), sprites):
                        sprite_hash = subpart['sprite_hash']
                        self.sprite_cache[sprite_hash] = sprite

        step = {
            "width": self.img.shape[1],
            "height": self.img.shape[0],
            "objects": candidates_in_step,
            "lives": lives,
            "action": action,
            "reward": reward,
            "done": done,
            "timestep": timestep,
            "num_episode": num_episode,
        }

        # New
        # ----------
        # create trajectory step
        # NOTE: We need this to use the GUI, uncomment if
        # new_trajectory is used
        '''
        candidates_in_step = {}
        for object_id in self.ids_in_frame:
            if not self.candidate_objects[object_id].breakdown:
                candidates_in_step[object_id] = self.candidate_objects[
                    object_id
                ].get_new_info_dict()
            else:
                subparts, self.bblock_next_id = self.candidate_objects[
                    object_id
                ].get_building_blocks(self.bblock_next_id, self.img)
                candidates_in_step.update(subparts)

        new_step = {
            "width": self.img.shape[1],
            "height": self.img.shape[0],
            "objects": candidates_in_step,
            "lives": lives,
            "action": action,
            "reward": reward,
            "done": done,
            "timestep": timestep,
            "num_episode": num_episode,
        }
        return step, new_step
        '''

        return step

    def _get_unmatched_objects(self, last_seen_cutoff, done):
        """Get only relevant objects for matching round.

        Args:
            last_seen_cutoff (int): Max tolerated number of frames since last
                seen object.
            done(bool): wether or not we reached the end of an episode.

        Returns:
            list: object ids for matching.

        -----
        TODO: Can I change:
            self.timestep - obj.last_seen_timestep -> obj.steps_since_last_seen
        TODO: get unmatched candidate_objects.
        """
        # NOTE(JP): When episode ends forget all the objects up to this point.
        if done: return []

        ids = []
        delete = []
        for object_id, obj in self.candidate_objects.iteritems():
            if self.timestep - obj.last_seen_timestep <= last_seen_cutoff:
                ids.append(obj.id)
            # else:
            #     obj.clear_memory()
        #     else:
        #         logging.debug("DELETE OBJECT: {}".format(obj.id))
        #         delete.append(obj.id)
        # for object_id in delete:
        #     del self.candidate_objects[object_id]

        return ids

    def _update_objects(self, timestep, done):
        """Update candidate objects with objects_in_frame.

        Perform N matching rounds until one of the following conditions are met:
            1. All the objects_in_frame have been matched to a candidate object.
            2. There are no more candidate objects to match. The remaining
                objects_in_frame are considered to be new objects.

        Args:
            idx (int): index for of processed frame.

        -----
        TODO: change name to candidates to be consistent with naming.
        NOTE: This should go in matcher it's the main matching loop.
        """
        # Manage first frame - add all objects
        # -----
        if timestep == 0:
            for idx, obj in self.objects_in_frame.iteritems():
                self.candidate_objects[obj.id] = obj
                self.ids_in_frame.add(obj.id)
            feature_vector = self.object_matcher.create_feature_vectors(
                self.candidate_objects, predicted=False
            )
            self.object_matcher.update_kdtree(feature_vector)
            return

        # Base case: n-rounds of matching
        # -----
        self.match_round = 1
        new_ids = []

        # get objects that will be matched
        objects_in_frame_ids = self.objects_in_frame.keys()
        unmatched_objects_ids = self._get_unmatched_objects(self.LAST_SEEN_CUTOFF, done)
        max_id = max(self.objects_in_frame.keys())

        while len(unmatched_objects_ids) > 0 and len(objects_in_frame_ids) > 0:
            # NOTE: creo que es redudante que le sume new_ids
            input_unmatched_objects_ids = set(unmatched_objects_ids)
            input_objects_in_frame_ids = set(objects_in_frame_ids + new_ids)

            # match objects to candidates
            unmatched_objects_ids, objects_in_frame_ids = self.object_matcher.match_and_update_objects(
                input_unmatched_objects_ids,
                input_objects_in_frame_ids
            )

            # add unrecognized objects to objects_in_frame. Include surplus of reparsed
            # objects and multiple match surplus.
            new_ids = [
                new_id for new_id in self.objects_in_frame.keys() if new_id > max_id
            ]
            max_id = max(self.objects_in_frame.keys())
            objects_in_frame_ids += new_ids
            self.match_round += 1

            stuck_in_loop = input_unmatched_objects_ids == set(unmatched_objects_ids)
            stuck_in_loop &= input_objects_in_frame_ids == set(objects_in_frame_ids + new_ids)

            # NOTE: think of a way for avoiding this break statement.
            if stuck_in_loop:
                break
        # Add remianing objects_in_frame as new objects
        if len(objects_in_frame_ids) > 0:

            # update id of unmatched objects_in_frame.
            for index, new_object_id in enumerate(objects_in_frame_ids):
                new_id = max(self.candidate_objects.keys()) + len(self.new_objects) + 1
                self.objects_in_frame[new_object_id].id = new_id
                self.new_objects[new_id] = self.objects_in_frame[new_object_id]
                # logging.debug("New id: {}".format(new_id))
                # logging.debug("~" * 50)

        self.candidate_objects.update(self.new_objects)
        self.ids_in_frame.update(self.new_objects.keys())

        # reset temporal variables
        self.new_objects = {}
        self.objects_in_frame = {}

    def _create_objects(self, segmented_image, initial_id=1, reparsed=False):
        """Create objects from segmented image.

        Take a segmented image and create objects_in_frame that will be matched to
        existing candidate objects.

        Two stages for objects_in_frame creation:
        1. Find connected components on the different color masks found in the image.
            Create objects that surpass a threshold of minimum number of colored pixels.
        2. All connected components below the number of pixels threshold will be
            reprocessed in a with colorless connected components. That will result
            in finding objects with multicolored sprites. (i.e. Demons in DemonAttack).

        Args:
            segmented_image (ndarray): 2D array with pixel-wise object labels.
            initial_id (int): initial id for new objects.
            reparsed (bool): True, if inside _reparsing procedure. False otherwise.

        Returns:
            dict: contains created objects.

        -----
        TODO: rename function to something like create_objects_from_labels
        """
        objects = {}
        medium_sized_objects = []
        new_id = initial_id

        # Stage 1: colored connected components
        # -----
        # create objects from colored labels
        for object_id in range(1, np.max(segmented_image) + 1):
            # convert pixel-values of single object to white. Everything else black.
            masked_segment = 255 * np.float32(segmented_image == object_id)
            # if the reparsed objects are to small. Then do not create object.
            if (
                np.count_nonzero(segmented_image == object_id)
                < self.MIN_PIXELS_AFTER_REPARSED
                and reparsed
            ):  # NOTE: I think we can get rid of this line
                continue
            # reparse medium sized objects with color free connected components
            if (
                np.count_nonzero(segmented_image == object_id)
                < self.MIN_PIXELS_SINGLE_COLOR
            ):
                medium_sized_objects.append(masked_segment)
                continue
            # create new object
            obj = _Object(new_id, self.timestep, reparsed, self.background)
            obj.update(self.timestep, masked_segment, self.img)
            objects[new_id] = obj
            new_id = max(objects.keys()) + 1

        # Stage 2: colorless connected components
        # -----
        # Iterate over medium objects and perform color free parse.
        if len(medium_sized_objects) > 0:
            # create empty canvas
            master = np.zeros_like(segmented_image, dtype=np.float64)
            # add small object segmented image to canvas
            for masked_segment in medium_sized_objects:
                master += masked_segment
            # color-free parsing
            master = master.astype(dtype=np.uint8)
            no_color_segmented_image = parse_img(master, True)

            # iterate over newly found objects
            for object_id in range(1, np.max(no_color_segmented_image) + 1):
                # convert pixel-values of single object to white. Everything else black.
                masked_segment = 255 * np.float32(no_color_segmented_image == object_id)
                # don't add objects if they are too small
                if (
                    np.count_nonzero(no_color_segmented_image == object_id)
                    <= self.MIN_PIXELS_OBJECT_CREATION
                ):
                    continue
                # create new object
                obj = _Object(new_id, self.timestep, reparsed, self.background)
                obj.update(self.timestep, masked_segment, self.img)
                # obj.update(masked_segment, self.timestep)
                objects[new_id] = obj
                new_id = max(objects.keys()) + 1

        return objects

    def _reparsing(self, object_t0, object_t1):
        """Try to reparse match between objects.

        Reparsing is needed when there is a surplus of pixels when substracting
        object_t0 shape to object_t1 shape. That indicates that some other objects
        is being considered as part of the object being updated. Create new object
        from surplus and add it to objects_in_frame.

        Do not reparse when:
            1. Object was product of reparsing.
            2. Object is close to en of screen (EOS).
            3. New shape's sprite is in object's set of seen sprites.
            4. Object's in frame sprite has been observed before.
            4. There is a part of the object missing. Ignore this because it will be
                handled by reinterpretation.

        Args:
            object_t0 (Object): Object from archive that will be updated.
            object_t1 (Object): Object from objects_in_frame that contains shape in current frame.

        -----
        TODO: makes sense to move to image_processing and manage object creation
        outside of function.
        TODO: change name to reparse().
        """
        new_objects = {}
        # 1. Object was product of reparsing.
        if object_t1.reparsed:
            return None, None, None
        # 2. Object is close to en of screen (EOS).
        # elif self._close_to_edge(
        #     object_t1, self.VERTICAL_THRESHOLD, self.HORIZONTAL_THRESHOLD
        # ):
        #     return None, None, None

        # 3. New shape's sprite is in object's set of seen sprites.
        elif object_t1.sprite_features in object_t0.sprite_set:
            return None, None, None
        # 4. If I've seen this sprite before don't reparse
        elif object_t1.sprite_features in self.seen_sprites:
            return None, None, None

        # get images
        img0 = object_t0.masked_image_segment
        img1 = object_t1.masked_image_segment

        # get bounding box for seen object
        x, y, w, h = object_t0.bounding_box

        # create template: object we are looking for.
        template0 = img0[y : y + h, x : x + w]

        # get matching point
        result = cv2.matchTemplate(img1, template0, method=cv2.TM_SQDIFF_NORMED)
        cv2.normalize(result, result, 0, 1, cv2.NORM_MINMAX, -1)

        # get the min and max "matching points in the image"
        _minVal, _maxVal, minLoc, maxLoc = cv2.minMaxLoc(result, None)

        # image where substraction will be performed
        subtracted_img = np.copy(img1)

        # get image segment to substract
        image_to_subtract = np.zeros_like(img1)

        # create segment to substract
        image_to_subtract[
            minLoc[1] : minLoc[1] + template0.shape[0],
            minLoc[0] : minLoc[0] + template0.shape[1],
        ] = template0

        # substraction operation
        subtracted_img -= image_to_subtract

        # This is the case when a part of the object disappeared.

        # We thought: don't do anything if there's a part missing---re-interpretation will handle it
        if np.any(subtracted_img < 0):
            # what if something dissapears and another thing appears elsewhere.
            return None, None, None

        # remove negative values from part of object that disappeared.
        subtracted_img = subtracted_img.astype(np.uint8)  # is it really needed

        # reparse image identify objects
        labels = parse_img(subtracted_img, single_channel=True)

        # Process reparsing output
        # ----------
        update = False
        # (case 1) if there is only one label, subtracted_img is all zeros and the match was perfect
        if np.max(labels) == 1:
            max_id = max(self.objects_in_frame.keys())
            new_objects = self._create_objects(labels, max_id + 1, True)

            # verify there objects reparsed object was created; passes 1px threshold.
            if len(new_objects) > 0:
                # update object_t1 with original shape from object_t0
                update = True

        # (case 2) if subtraction creates multiple components, we're assuming it's an artifact
        # of sprite change, and doing nothing.
        elif np.max(labels) > 1:
            # add surpluss of shapes to objects_in_frame
            max_id = max(self.objects_in_frame.keys())
            new_objects = self._create_objects(labels, max_id + 1, True)
            # update object_t1 with original shape from object_t0
            update = True

        return new_objects, update, image_to_subtract

    def _add_new_object(self, obj_id, verbose=False):
        """Add a new object to global dict of new_objects.

        Args:
            obj_id (int): id from object_to_match dict.
        ----
        TODO: new name add_to_new_objects().
        """
        new_id = max(self.candidate_objects.keys()) + len(self.new_objects) + 1
        self.objects_in_frame[obj_id].id = new_id
        self.new_objects[new_id] = self.objects_in_frame[obj_id]
        self.ids_in_frame.add(new_id)
        if verbose:
            logging.debug("New id: {}".format(new_id))
            logging.debug("~" * 50)


    # HACK(GENERAL: Hard coding - should change with screen size?)
    def _close_to_edge(self, obj, VERTICAL_THRESHOLD=0.025, HORIZONTAL_THRESHOLD=0.075):
        """DEPRECATED: we will not use this feature.

        Determine if object is near the edge of the image by some threshold.

        Args:
            obj (Object):instance from local Object class.
            VERTICAL_THRESHOLD (float, optional): threshold for upper and lower edges. Defaults to .025.
            HORIZONTAL_THRESHOLD (float, optional): threshold for right and left edges. Defaults to .075.

        Returns:
            bool: True if object is near the edge. False otherwise.
        ---------
        NOTE:
        In CV2 images. The top of the image has a 0 value on the y axis. As you go
        down the value increases. This is counter intuitive.
        NOTE: This function should go elsewhere. It's not essential to Tracker.
        """
        # horizontal thresholds
        # ------
        horizontal_edge_tolerance = self.img.shape[1] * HORIZONTAL_THRESHOLD
        left = horizontal_edge_tolerance
        right = self.img.shape[1] - horizontal_edge_tolerance
        if obj.centroid[0] <= left or obj.centroid[0] >= right:
            return True

        # vertical thresholds
        # ------
        vertical_edge_tolerance = self.img.shape[0] * VERTICAL_THRESHOLD
        up = vertical_edge_tolerance
        down = self.img.shape[0] - vertical_edge_tolerance
        if obj.centroid[1] >= down or obj.centroid[1] <= up:
            return True

        # not close to the edge
        return False


#####################
#                   #
#      testing      #
#                   #
#####################

FLAGS = flags.FLAGS
# flags.DEFINE_string("game", "Breakout", "Name of game executed.")
flags.DEFINE_boolean(
    "new_trajectory", True, "Indicate whether we want to record a new trajectory."
)
# flags.DEFINE_integer(
#     "num_timesteps",
#     250,
#     "Number of timesteps to take in recorded trajectory.",
# )
# flags.DEFINE_integer(
#     "generic_burn", 0, "Number of timesteps of generic burn-in.", short_name="gb",
# )
# flags.DEFINE_integer(
#     "class_burn",
#     5,
#     "Number of timesteps of burn-in for class information collection.",
#     short_name="cb",
# )

"""
How to use
----------

    >>> python perception/conncomp/tracker.py --game="SpaceInvaders"
    Load images...
    Using old trajectory
    Total 50 frames in the gif!
    ---------------

    Start perception...
    50it [00:03, 13.12it/s]
    Done
"""


def main(argv):
    # 0. set random seeds
    seed = 0
    random.seed(seed)
    np.random.seed(seed)

    # 1. define gif_filename
    cwd = os.getcwd()
    gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"

    print "Load images..."
    # 2. Get images of atari.
    if FLAGS.new_trajectory:
        print ("Collecting new trajectory")
        env = gym.make("{}-v0".format(FLAGS.game_name))
        imgs, actions, lives, rewards = collect_video(
            env, num_timesteps=FLAGS.num_timesteps, seed=seed
        )
    else:
        print ("Using old trajectory")
        imgs = open_gif(gif_filename.format(FLAGS.game_name))
        # lives = 1
    print "-" * 15

    # 2.1 init tracker
    tracker = Tracker()

    tracker.game = FLAGS.game_name

    # 3. run perception
    print "\nStart perception..."
    tracker.run_perception(imgs[:], lives, actions)

    # 4. convert trajectories, ad lives reported by gym to trajectory
    # new_trajectory = tracker.convert_trajectory(tracker.trajectory, imgs, lives, actions)

    # 5. create sprite counters
    (
        color_sprite_counter,
        grayscale_sprite_counter,
        hashes_to_sprites,
    ) = tracker.create_sprite_counter(tracker.new_trajectory)

    print "Done"


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
