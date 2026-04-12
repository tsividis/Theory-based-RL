"""
object_matcher.py
----------
This class manages the matching of candidate objects in tracker with objects found
in a game frame.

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
)

#####################
#                   #
#      Matcher      #
#                   #
#####################


class ObjectMatcher(object):
    """
    Manages matching procedure between candidate objects and objects found in frame.

    Attributes:
        tracker (Object): Custom object that orchestrate object tracking.
        class_manager (Object): Custom object that manages the notion of classes.
        kdtree (Object): data structure used for computing distances between objects.
        stats (dict): dict that contains distributional bounds.
        feature_vectors (list): container for observered feature vectors; used for normalization.
        moving_distances (list): container for observed feature distance in a match.
        epsilon (int): epsilon for considering a object as moving object.
    """

    def __init__(self, tracker):
        self.tracker = tracker
        self.class_manager = tracker.class_manager
        self.kdtree = None
        self.stats = defaultdict(dict)
        self.feature_vectors = []
        self.moving_distances = []
        self.MOVEMENT_EPSILON = 3  # NOTE: Carnival it previously was 1.... Try to reduce to 1
        self._init_stats()

    # Public
    # -------------

    def match_and_update_objects(self, unmatched_objects_ids, objects_in_frame_ids, verbose=False):
        """Match elements in objects_in_frame to candidate object.

        Args:
            unmatched_objects (list): ids of elements in objects that don't have a match.
            unmatched_temporal_objects (list): ids of elements in temporal_objects that don't have a match.

        Returns:
            list: ids of elements in objects that don't have a match.
            list: ids of elements in temporal_objects that don't have a match.
        ----------
        TODO: when creating feature_vector we can create map that guarantees correct id translation
        TODO: create a list for the objects that will be new objects.
        TODO: Rethink the mapping of the ids and basically the whole function.
        TODO: Rename function... what this function is really doing is processing the match
        """

        # get subset of objects that will be matched.
        candidate_subset = {
            obj_id: self.tracker.candidate_objects[obj_id]
            for obj_id in unmatched_objects_ids
        }
        objects_in_frame_subset = {
            obj_id: self.tracker.objects_in_frame[obj_id]
            for obj_id in objects_in_frame_ids
        }

        unassigned_objects_in_frame = set(objects_in_frame_subset.keys())

        # get best possible candidate for each object in frame
        # TODO: Decouple and use json representtion
        dist, ids, match_results = self._match_candidates_to_shapes(
            candidate_subset,
            objects_in_frame_subset,
            self.tracker.K_VERIFYING_CANDIDATES,
        )
        # annoying lines because of output data; this will be removed with json.
        ids = ids[:, 0]

        # iterate over candidate objects;
        # find object(s)_in_frame which point to candidate object
        residual_objects_in_frame = []
        residual_candidates = []
        for i in range(len(candidate_subset)):
            object_id = candidate_subset.keys()[i]  # HACK: risky move
            obj = candidate_subset[object_id]

            # match indices from object_subset to objects_in_frame
            idx_match = np.where(ids == i)

            # edge case 1
            # ------
            # more than 1 object match
            if len(idx_match[0]) > 1:

                # get closest matching element idx_match-ids
                argmin_distances = np.argmin(dist[idx_match])

                # get id from closest object_to_match element
                tmp_id = idx_match[0][argmin_distances]
                matching_object_id = objects_in_frame_subset.keys()[tmp_id]
                unassigned_objects_in_frame.discard(matching_object_id)
                distance = dist[idx_match].flatten()[argmin_distances]

                # TODO: The try match could potentially be avoided because I have al the info in match results.
                # XXX: OPTIMIZE
                self._manage_match(obj, matching_object_id, distance)

                # prepare objects_in_frame that matched current object (from archive)
                # so that we can process them.
                unmatched_objects_in_frame = zip(
                    np.delete(idx_match[0], argmin_distances),
                    np.delete(dist[idx_match], argmin_distances),
                )

                # Iterate over list of unmatched objects and decide what to do with
                # surplus of objects_in_frame:
                #   1. Create new object if embedding distance is bigger than threshold.
                #   2. Save object for a 2nd round of matching.
                for _new_object_id, new_object_dist in unmatched_objects_in_frame:
                    new_object_id = objects_in_frame_subset.keys()[_new_object_id]
                    if new_object_dist < self.stats["dfeature_vector"]["ub"]:
                        residual_objects_in_frame.append(new_object_id)
                    else:
                        if verbose:
                            logging.debug("Conflict on multiple match and exceeded threshold: {}".format(object_id))
                            logging.debug("{} < {}".format(
                                    self.stats["dfeature_vector"]["ub"], new_object_dist
                                )
                            )
                        self.tracker._add_new_object(new_object_id)

            # edge case 2
            # ------
            # no matching object_to_match was found for current object
            # possible explanations: destroyed/occluded/error
            elif len(idx_match[0]) == 0:
                residual_candidates.append(object_id)

            # base case
            # ------
            # 1-to-1 match, single object found
            else:
                tmp_id = idx_match[0][0]
                matching_object_id = objects_in_frame_subset.keys()[tmp_id]
                unassigned_objects_in_frame.discard(matching_object_id)
                distance = dist[idx_match][0][0]
                # TODO: The try match could potentially be avoided because I have al the info in match results.
                # XXX: OPTIMIZE
                self._manage_match(obj, matching_object_id, distance)

        # verify which objects in frame where not assigned
        unassigned_objects_in_frame.update(residual_objects_in_frame)
        # return unmatched objects from both sets for a 2nd round of matching
        return residual_candidates, list(unassigned_objects_in_frame)

    def create_feature_vectors(self, objects, predicted=False):
        """Create and normalize feature_vector.

        Args:
            objects (dict): contains set of objects which will be used to create feature_vector.
            predicted (bool, optional): use predicted centroid for feature_vector. Defaults to False.

        Returns:
            ndarray: 2D array with one feature_vector for each object.
        """
        # get feature_vector for current frame objects 
        size = len(objects.keys())
        feature_vectors = np.zeros((size, 17))

        # iterate over objects
        for index, obj in enumerate(objects.values()):
            idx, obj_feature_vector = obj.get_feature_vector(predicted=predicted)
            feature_vectors[index] = obj_feature_vector

        # Limit number of stored datapoints
        # if len(self.moving_distances) > 27000:
        #     self.moving_distances = self.moving_distances[-25000:]
        # store feature_vectors for normalization purposes
        self.feature_vectors += list(feature_vectors)

        # normalize feature_vector
        return self.normalize_feature_vectors(feature_vectors)

    def normalize_feature_vectors(self, feature_vectors):
        """Normalize feature_vector.

        Args:
            feature_vectors (ndarray): 2D array with one feature_vector for each object.

        Returns:
            ndarray: 2D array with one normalized feature_vector for each object.
        """
        # normalize
        normalized = (
            feature_vectors - self.stats["feature_vector"]["mean"]
        ) / self.stats["feature_vector"]["std"]
        # rescaling
        normalized[:, :2] = normalized[:, :2] * self.tracker.relative_centroid
        normalized[:, 2:4] = normalized[:, 2:4] * self.tracker.relative_velocity
        normalized[:, 4] = normalized[:, 4] * self.tracker.relative_timestep_penalty
        normalized[:, 5:7] = normalized[:, 5:7] * self.tracker.relative_shape
        normalized[:, 7:10] = normalized[:, 7:10] * self.tracker.relative_color
        normalized[:, 10:16] = normalized[:, 10:16] * self.tracker.relative_hu_moments
        normalized[:, 16] = normalized[:, 16] * self.tracker.relative_area
        return normalized

    def normalize_view(self, view):
        """
        Rescale view for matching.
        """
        # normalize
        normalized = (view - self.stats["feature_vector"]["mean"]) / self.stats[
            "feature_vector"
        ]["std"]

        # rescaling
        normalized[:2] *= self.tracker._relative_centroid
        normalized[2:4] *= self.tracker._relative_velocity
        normalized[4] *= self.tracker._relative_timestep_penalty
        normalized[5:7] *= self.tracker._relative_shape
        normalized[7:10] *= self.tracker._relative_color
        normalized[10:16] *= self.tracker._relative_hu_moments
        normalized[16] *= self.tracker._relative_area
        return normalized

    def normalize_shape_features(self, shape_features):
        """
        Rescale view for matching.
        """
        # normalize
        normalized = (
            shape_features - self.stats["feature_vector"]["mean"][5:]
        ) / self.stats["feature_vector"]["std"][5:]
        # rescaling
        normalized[:, :2] = normalized[:, :2] * self.tracker.relative_shape
        normalized[:, 2:5] = normalized[:, 2:5] * self.tracker.relative_color
        normalized[:, 5:11] = normalized[:, 5:11] * self.tracker.relative_hu_moments
        normalized[:, 11] = normalized[:, 11] * self.tracker.relative_area
        return normalized

    def cache_stats(self):
        """Compute auxilary statistics.
        """
        K = 1000
        # feature_vector
        # ----------
        self.stats["feature_vector"]["count"] = len(self.feature_vectors)
        if self.stats["feature_vector"]["count"] > 10:
            self.stats["feature_vector"]["mean"] = np.mean(self.feature_vectors[-K:], axis=0)
            self.stats["feature_vector"]["std"] = np.std(self.feature_vectors[-K:], axis=0)
            self.stats["feature_vector"]["std"][
                self.stats["feature_vector"]["std"] == 0.
            ] = 1.00

        # dfeature_vector
        # ----------
        self.stats["dfeature_vector"]["count"] = len(self.moving_distances)
        if len(self.moving_distances) > 10:
            self.stats["dfeature_vector"]["mean"] = np.mean(self.moving_distances[-K:])
            self.stats["dfeature_vector"]["std"] = np.std(self.moving_distances[-K:])
            self.stats["dfeature_vector"]["ub"] = (
                self.stats["dfeature_vector"]["mean"]
                + self.stats["dfeature_vector"]["std"] * self.tracker.DISTANCE_STDS
            )

    def update_kdtree(self, feature_vectors, leaf_size=8):
        """Update kdtree."""
        self.kdtree = KDTree(feature_vectors, leaf_size=8)

    # Matching helpers
    # ~~~~~

    def _try_to_match(self, obj, matching_object_id, distance, verbose=False):
        """Verify that match simulation passes all rejection criterion.

        Args:
            obj (Object): a custom Object.
            matching_object_id (int): id for object in frame.
            distance (float): euclidean distance between enhanced feature vector of
                matching objects.
        Returns:
            bool: True for a valid match. False otherwise.
            Object: object match simulation.
            dict: new objects found in reparsing.
        """
        # if distance is within threshold
        if distance < self.stats["dfeature_vector"]["ub"]:

            # add view for normalization
            # TODO: OPTIMIZE
            new_objects = {}
            tmp = self.tracker.objects_in_frame[matching_object_id].copy(views=False)
            new_objects, update, masked_image_segment = self.tracker._reparsing(
                obj, self.tracker.objects_in_frame[matching_object_id]
            )
            if update:
                tmp.update_shape(self.tracker.timestep, masked_image_segment)

            # simulate update
            sim = obj.simulate_update(tmp)

            # verify object rejection criteria
            if obj.verify_match(sim, verbose):

                # feature specific distributional verification
                if self._class_rejection_criterion(sim, verbose):
                    return True, tmp, new_objects, sim
                else:
                    if verbose:
                        logging.debug("Class specific criteria: {}".format(obj.id))
                    return False, None, None, None
            else:
                if verbose:
                    logging.debug("Object criteria rejection: {}".format(obj.id))
                return False, None, None, None
        else:
            if verbose:
                logging.debug("Feature distance threshold: {}".format(obj.id))
                logging.debug("{} < {}".format(self.stats["dfeature_vector"]["ub"],distance))
            return False, None, None, None

    def _manage_match(self, obj, matching_object_id, distance):
        """Verify if match is valid and execute. Otherwise, create new object.

        Args:
            obj (Object): a custom Object.
            matching_object_id (int): id for object in frame.
            distance (float): euclidean distance between enhanced feature vector of
                matching objects.
        """
        # Verify that match is not rejected by criterion (match-distance, Object, Class)
        valid_match, tmp, new_objects, _ = self._try_to_match(
            obj, matching_object_id, distance, verbose=False
        )

        # If match is valid, save information and execute match
        if valid_match:
            self._execute_match(obj, tmp)
            self._save_match_info(obj, distance)
            if new_objects:
                self.tracker.objects_in_frame.update(new_objects)

        # If match is rejected, create new object
        else:
            self.tracker._add_new_object(matching_object_id, verbose=False)

    def _save_match_info(self, obj, distance):
        """Save relevant information from matched object.

        Args:
            obj (Object): a custom Object. Candidate object that will be updated.
            distance (float): euclidean distance between enhanced feature vector of
                matching objects.
        TODO: Limit amount of information that can be stored. 10K or 100K
        """
        # if object is not exact match add to view_difference aux list
        if np.any(obj.centroid_delta >= 1):
            # Limit number of stored datapoints
            # if len(self.moving_distances) > 12000:
            #     self.moving_distances = self.moving_distances[-10000:]
            self.moving_distances.append(distance)

    def _execute_match(self, obj, tmp):
        """Update candidate object with object in frame.

        Args:
            obj (Object): a custom Object. Candidate object that will be updated.
            tmp (Object): a custom Object that contains the information of how obj
                would look if we actually do the update.
        """
        obj.update(tmp.creation_timestep, tmp.masked_image_segment, self.tracker.img)
        self.tracker.ids_in_frame.add(obj.id)

    def _match_candidates_to_shapes(
        self, candidate_subset, objects_in_frame_subset, k=3
    ):
        """Enhanced best match.

        The process to enhance matching is the following:
            1. Find k closests candidates for each object_in_frame.
            2. Simulate updating the candidate object with the object_in_frame.
            3. Pick the candidate object that has least feature distance between its
                original state and the updated step.

        This is a high cost operation because we make copies of the candidate objects
        in order to simulate.

        Args:
            candidate_subset (dict): set of candidate objects to match.
            objects_in_frame_subset (dict): set of objects_in_frame to match.
            k (int, optional): Number of closest candidate objects to verify and
                evaluate. Defaults to 3.

        ----------
        TODO:
        Change structure of output to a json type structure where we have all the
        information in an easy access way and we don't have to constantly remap
        the indexes.
        TODO: create function to match a single candidate
        """
        match_results = {}

        # generate feature vectors for subsets of objects that will be matched.
        candidates = self.create_feature_vectors(candidate_subset, predicted=True)
        objects_in_frame = self.create_feature_vectors(objects_in_frame_subset)

        self.update_kdtree(candidates)

        # get k closest candidates for each object in frame.
        k = min(k, len(self.kdtree.data))
        dist, ids = self.kdtree.query(objects_in_frame, k)

        # NOTE: I think that I can change this.
        aux_dist = np.ones((len(objects_in_frame_subset), 1)) * 999999
        aux_id = np.ones((len(objects_in_frame_subset), 1)) * 999999

        # iterate over objects_in_frame
        for index, _ in enumerate(objects_in_frame_subset):
            matching_candidate_ids = ids[index]
            object_in_frame_id = objects_in_frame_subset.keys()[index]
            object_in_frame = objects_in_frame_subset[object_in_frame_id]

            # update objects
            candidates = []
            rejected_candidates = []

            # iterate over k candidate objects and recompute distance using feature
            # vector with velocity and centroid.
            for subindex, idx in enumerate(matching_candidate_ids):
                candidate_id = candidate_subset.keys()[idx]
                candidate_object = candidate_subset[candidate_id]

                # simulate candidate object update with object_in_frame
                # updated_candidate_object = candidate_object.simulate_update(object_in_frame)

                valid_match, _, _, updated_candidate_object = self._try_to_match(
                    candidate_object, object_in_frame_id, 0, verbose=False
                )

                if not valid_match:
                    rejected_candidates.append(tuple((dist[index, subindex], 8888888,  idx, candidate_id)))
                    continue

                # normalize candidate view and updated_candidate view
                norm_view = self.normalize_view(candidate_object.views[-1])
                norm_updated_view = self.normalize_view(
                    updated_candidate_object.views[-1]
                )
                # compute euclidean distance between views
                distance = np.linalg.norm(norm_view - norm_updated_view)
                # save information for candidate
                candidates.append(tuple((dist[index, subindex], distance, idx, candidate_id)))

            if len(candidates) == 0:
                continue

            # get best match: min distance
            candidates.sort(key=lambda d: d[1])
            best_match = min(candidates, key=lambda d: d[0])
            aux_dist[index] = best_match[0]
            aux_id[index] = best_match[2]

            match_results[object_in_frame_id] = {
                "distance": best_match[0],
                "enhanced_distance": best_match[1],
                "candidate_id": best_match[3],
                "candidate_matching_information":{
                    "candidates": candidates,
                    "rejected": rejected_candidates
                }
            }
        return aux_dist, aux_id, match_results

    def _class_rejection_criterion(self, obj, verbose=False):
        """Class rejection criteria.

        Args:
            obj (Object): a custom Object that has simulated the match.
        ----
        TODO: This could go inside the object. No need to be in tracker. Rejection
            information is contained in object_class. or inside the class itself.
        TODO: could make a class or fn script out of this single function.
        """
        def log_error(feature_name, obj_id, class_id, lower_bound, upper_bound, value, verbose):
            if not verbose:
                return
            logging.debug("")
            logging.debug("{} changed: {}".format(feature_name, obj_id))
            logging.debug("Class id: {}".format(class_id))
            logging.debug("[{} , {}]".format(lower_bound,upper_bound))
            logging.debug("Value: {}".format(value))

        # CLASS CRITERION
        # ----------
        if (
            self.tracker.timestep > self.class_manager.class_burn
            and obj.class_id != "999" # HACK(JP): Link this to a hyperparameters somewhere
            and self.tracker.class_rejection_active
        ):

            # class closeness
            # -----
            # BUG: This rejection criteria is not robust for late game where there are a
            # lot of sprites for similar objects. Setting to 25 temporarily
            # -----
            # get closests classes of closests feature vectors
            # class_closeness = self.class_manager.get_closeness_to_classes(
            #     obj.get_shape_features()
            # )
            # if not self.class_manager.verify_object_class(class_closeness, obj, verbose) or True:
            #     if verbose:
            #         # print obj.class_id
            #         logging.debug("Verification failed")
            #         # print k_closest_sprites
            #     return False

            class_object = self.class_manager.classes[obj.class_id]

            # velocity
            # -----
            #TODO: write conditions on top
            if self.MOVEMENT_EPSILON <= abs(obj.centroid_delta[0]) or self.MOVEMENT_EPSILON <= abs(
                obj.centroid_delta[1]
            ):

                dx = class_object.ub[2] < abs(obj.velocity[0])
                dx |= class_object.lb[2] > abs(obj.velocity[0])

                if dx and class_object.ub[2] != class_object.lb[2]:
                    log_error("dx", obj.id, obj.class_id, class_object.lb[2], class_object.ub[2], obj.velocity[0], verbose)
                    return False

                dy = class_object.ub[3] < abs(obj.velocity[1])
                dy |= class_object.lb[3] > abs(obj.velocity[1])

                if dy and class_object.ub[3] != class_object.lb[3]:
                    log_error("dy", obj.id, obj.class_id, class_object.lb[3], class_object.ub[3], obj.velocity[1], verbose)
                    return False

            # disappear
            # -----
            # HACK: Adding a special tolerance(+/-1) level to disappearing criteria.
            disappear = (class_object.ub[4] + 1) < obj.steps_since_last_seen
            disappear |= (class_object.lb[4] - 1) > obj.steps_since_last_seen
            if disappear and class_object.ub[4] != class_object.lb[4]:
                log_error("steps_since_last_seen", obj.id, obj.class_id, class_object.lb[4], class_object.ub[4], obj.steps_since_last_seen, verbose)
                return False

            # # shape - Area
            # # ------
            # # NOTE: Not convinced that it is better to have this. It causes severe
            # # problems in object occlusions scenarios.
            # area = class_object.ub[16] < obj.area
            # area |= class_object.lb[16] > obj.area

            # if area and class_object.ub[16] != class_object.lb[16]:
                # log_error("dx", obj.id, obj.class_id, class_object.lb[16], class_object.ub[16], obj.area, verbose)
            #     return False

        return True

    def _init_stats(self):
        """Init auxilary statistics.
        -----
        TODO: Create an object for stats.
        """
        keys = ["feature_vector", "dfeature_vector"]
        for k in keys:
            self.stats[k] = {
                "count": 0,
                "ub": float("inf"),
                "lb": float("-inf"),
            }
        self.stats["dfeature_vector"]["mean"] = 0
        self.stats["dfeature_vector"]["std"] = 1
        self.stats["feature_vector"]["mean"] = np.zeros(17)
        self.stats["feature_vector"]["std"] = np.ones(17)

#####################
#                   #
#      testing      #
#                   #
#####################

"""
How to use
----------
"""


def main(argv):
    print "Test 0.0"


if __name__ == "__main__":
    app.run(main)
