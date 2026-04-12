"""
class manager.py
----------

A class that handles the task of classifying shapes in classes. This object posits
new classes and assigns objects to existing ones as well.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict, Counter

# Third party
from absl import app
from absl import logging
from absl import flags
import cv2
import ipdb
from IPython import embed
from pprint import pprint
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import KDTree

# Local
from perception.conncomp.object_class import ObjectClass as _ObjectClass
from object_concept_parser import is_bullet

FLAGS = flags.FLAGS
#####################
#                   #
#   Class Manager   #
#                   #
#####################


class ClassManager(object):
    """
    A class that handles the task of classifying shapes in classes. This object posits
    new classes and assigns objects to existing ones as well.

    Attributes:
        tracker (obj): tracker class that contains global information
            related to object tracking.
        classes (dict): collection of classes with their id as key.
        shape_features (list): list of seen shape feature vectors in current timestep
            for classes.
        object_to_class_id (dict): object to class id. Is this necessary we
            have this information inside the object.
        features_to_class (dict): shape feature vectors to class.
        closest_class_distances (list): container for storing distance found between
            two closest classes. Used for calculating a distributional bound on distance
            between classes.
        MIN_RATIO (float): ratio of sprite appearance in class relative to appearance
            in whole game in order to be considered as featured sprite for class.

    TODO: change name to ObjectClassDetector.
    """

    def __init__(self, tracker):
        self.tracker = tracker
        self.class_burn = FLAGS.class_burn
        self.classes = {}
        self.shape_features = []
        self.object_to_class_id = {}
        self.features_to_class = {}
        self.closest_class_distances = []
        # Adjustable parameters - move to tracker.
        self.MIN_SPRITE_APPEARANCE_SHARE = tracker.MIN_SPRITE_APPEARANCE_SHARE
        # DEBUG
        self.mystery_objects = set()
        # NOTE(JP): new
        self.DEFAULT_CLASS = "999"
        self.BULLET_CLASS = "777"

    # Public
    # -------------

    def update(self):
        """Entry point to the class managing module.
        """
        # Don't do anything if we are in burn-in frame
        if self.tracker.timestep < self.class_burn:
            return
        # Init classes when burn-in frames are done.
        elif self.tracker.timestep == self.class_burn:
            self._init_classes()
            self._update_classes()
        # Base case
        else:
            # Update objects found in frame: assign them a class.
            self._update_objects()
            # Update class information: representative sprite features sprites
            self._update_classes()

    def create_class(self, sprite_hash):
        """Create class if conditions are met.

        The conditions include:
            1. Sprite is not assigned to a class.***
            2. Surpasses required appearance ratio.

        Args:
            sprite (str): a string representation of an object sprite.
            sprite_dominance (float, optional): Percentage of total sprite appearance
                throughout game needed to be considered a new class. Defaults to .50.
        -----
        TODO: I need to add the restriction of only grabbing unassigned objects. It
        seems unlikely that when creating a new class the most common sprite will
        appear anywhere since it is a very different it should only include the object.
        TODO: move to ObjectClass init()
        """
        # condition 1: sprite is not assigned to another class
        if sprite_hash in self.features_to_class:
            return

        if len(self.classes) > 0:
            self._update_classes()
            class_closeness = self.get_closeness_to_classes(sprite_hash)
            class_id = self.get_closest_class(class_closeness, initial=True)

            if class_id != self.DEFAULT_CLASS:
                return

        sprite_hash_counter = Counter()
        new_class = _ObjectClass(str(len(self.classes)), self.tracker)

        # get objects that contain sprite
        for _, obj in self.tracker.candidate_objects.iteritems():
            if obj.get_most_common_sprite() == sprite_hash:
                sprite_hash_counter += obj.get_sprite_counter()

        # compute sprite counter for all objects that include sprite
        for s, count in sprite_hash_counter.iteritems():
            if count > self.tracker.color_sprite_counter[s] * self.MIN_SPRITE_APPEARANCE_SHARE:
                # new_class.sprites.add(s)
                new_class.sprite_counter[s] = count
                new_class.principal_shape_feature_vectors.add(sprite_hash)
                self.features_to_class[s] = new_class

        # create class if there is at least one sprite
        if len(new_class.sprite_counter.values()) > 0:
            self.classes[new_class.id] = new_class

    def get_closeness_to_classes(self, object_shape_features, log=False):
        """Get closest class using shape feature vector.

        Args:
            obj (Object): A custom Object.

        Returns:
            UPDATE

        -----
        TODO: Think of a different way for managing when we didn't found a close match.
        TODO: Threshold is an arbitrary number, eventually have to do something about this.
        NOTE: Since we get the closest possible match then it is highly unlikely that
            we end up with a really big number.
        TODO: compute object distance to available classes.
        """
        # get shape feature vector
        object_features = np.array(object_shape_features).reshape(
            1, len(object_shape_features)
        )
        # normalize vectors
        norm_object_features = self.tracker.object_matcher.normalize_shape_features(object_features)
        norm_shape_features = self.tracker.object_matcher.normalize_shape_features(self.shape_features)

        # compute distance between object and feature vectors in classes.
        distance = np.linalg.norm(norm_object_features - norm_shape_features, axis=1)

        tmp = defaultdict(list)
        for v , dist in zip(self.shape_features, distance):
            class_id = self.features_to_class[tuple(v)].id
            tmp[class_id].append(dist)

        class_closeness = [(k, np.mean(v)) for k, v in tmp.iteritems()]
        class_closeness.sort(key=lambda x: x[1])

        return class_closeness

    def get_distance_to_class(self, class_closeness, class_id):
        """Get object distance to class. Need intermediate values classes.

        This function will return infinity if the desired class is not within the k
        closest class in data structure class_closeness.
        -----
        TODO: Move to ObjectClass.
        """
        for id, mean_distance in class_closeness:
            if id == class_id:
                return mean_distance
        return float("inf")

    def get_closest_class(self, class_closeness, verbose=False, initial=False):
        """Get closest class using shape feature vector.

        Args:
            obj (Object): A custom Object.

        Returns:
            int: id for closest class.
        -----
        TODO: Think of a different way for managing when we didn't found a close match.
        TODO: Threshold is an arbitrary number, eventually have to do something about this.
        NOTE: Since we get the closest possible match then it is highly unlikely that
            we end up with a really big number.
        TODO: Move to ObjectClass.
        """
        # class_closeness = self.get_closeness_to_classes(obj.get_shape_features())
        closest_class_id = class_closeness[0][0]
        closest_class_dist = class_closeness[0][1]
        self.closest_class_distances.append(closest_class_dist) #TODO: move inside the if-else statement inside of threshold

        MAX_DIST = self._distance_to_class_threshold() if not initial else 1

        # verify that this is being used at all. I have the feeling that it is not useful right now.
        if closest_class_dist < MAX_DIST: # NOTE: This will depend heavily in the game
            return closest_class_id
        else:
            if verbose:
                logging.debug("Closest class ({}) is not that close".format(closest_class_id))
                logging.debug("{} < {}".format(MAX_DIST, closest_class_dist))
            return self.DEFAULT_CLASS

    def verify_object_class(self, class_closeness, obj, verbose=False):
        """Verify that class associated to object is within distributional bounds.

        Verify the class associate with an object is either the closest class
        associated to an object or within one standar deviation of the closest class.

        Args:
            class_closeness (list): ordered list of tuples with class and distance.
                Order is ascending with respect to distance.
            obj (Object): custom Object.
            log (bool, optional): indicates whether to print log information. Defaults to False.

        Returns:
            bool: True, if class assigned to object is within distributional bounds. False, otherwise.
        -----
        NOTE: We need to change the threshold. Currently using an arbitrary number an
            upper bound provided by the closest class and the std in the distances.
        TODO: Move to ObjectClass.
        IMPORTANT NOTE: why am I adding closest_class_dist
        """
        closest_class_id = class_closeness[0][0]
        closest_class_dist = class_closeness[0][1]
        class_dist = self.get_distance_to_class(class_closeness, obj.class_id)

        std = np.std([c[1] for c in class_closeness], axis=0)
        MAX_DIST = self._distance_to_class_threshold()
        threshold = closest_class_dist + std * self.tracker.CLASS_CLOSENESS_STDS
        if class_dist < threshold:
            return True
        else:
            if verbose:
                logging.debug("class closeness rejection: {}".format(obj.id))
                logging.debug("{} < {}".format(threshold, class_dist))
                logging.debug("closest class {} ".format(closest_class_id))
            return False

    def get_class_descriptions(self):
        """Get descriptive information for known classes.
        """
        return {str(k): v.describe() for k, v in self.classes.iteritems()}

    # Private
    # -------------

    def _init_classes(self):
        """Initiate classes.
        """
        for sprite_hash, count in self.tracker.color_sprite_counter.most_common():
            self.create_class(sprite_hash)

        # HACK(JP): bullet class.
        new_class = _ObjectClass("777", self.tracker)
        self.classes[new_class.id] = new_class

    def _update_objects(self):
        """Verify if sprite is in seen sprites.
        """
        # assign objects in frame to classes
        for object_id in self.tracker.ids_in_frame:
            self._process_object(object_id)

    def _update_classes(self):
        """Update class information at the end of a frame.

        NOTE(JP): why are reinitializing shape features at every step. I think it's
        because principal shape features are not static as we gather more evidence some
        shape feature vectors become principal and other drop out of being principal.
        """
        # update sprite counters in classes
        shape_features = []
        for class_id, class_object in self.classes.iteritems():
            class_object.update(self.tracker.color_sprite_counter)
            for features in class_object.principal_shape_feature_vectors:
                shape_features.append(features)
                self.features_to_class[features] = class_object

        if len(shape_features) == 0:
            logging.info("For some reason there are no shape features.")
            logging.info("Number of classes: {}".format(self.classes))
            logging.info( "Number of shape feature vectors: {}".format(
                    len(
                        [
                            v
                            for _, c in self.classes.iteritems()
                            for v in c.principal_shape_feature_vectors
                        ]

                    )
                )
            )
        self.shape_features = np.array(shape_features)

    def _process_object(self, object_id, verbose=False):
        """Process and assign a class to objects found in frame.

        By the time we are updating objects, we have already made a decision about
        assigning a shape found in the frame to a seen candidate object.

        Args:
            object_id (int): id for object in frame.
        """
        obj = self.tracker.candidate_objects[object_id]
        agent = self.tracker.get_agent_object()

        if self.tracker._close_to_edge(
            obj,
            self.tracker.VERTICAL_THRESHOLD,
            self.tracker.HORIZONTAL_THRESHOLD
        ):
            return

        # HACK(JP): Hard code bullet class
        # ----
        AGE_THRESHOLD_CHANGE_CLASS = 50
        if obj.class_age > AGE_THRESHOLD_CHANGE_CLASS:
            class_object = self.classes[obj.class_id]
            self._assign_class_to_object(obj, class_object.id, enforce=True)

        elif is_bullet(obj, agent):
            self._assign_class_to_object(obj, self.BULLET_CLASS, enforce=True)
        # sprite exists in our registers for sprites
        elif obj.sprite_hash in self.features_to_class.keys():
            class_object = self.features_to_class[obj.sprite_hash]
            self._assign_class_to_object(obj, class_object.id, enforce=True)

        # no class assigned sprite yet
        # and We are done with the last burn in frame
        elif self.tracker.timestep > self.class_burn:
            # NOTE(JP): Don't update object when there is no shape features in class manager.
            if len(self.shape_features) == 0:
                return

            class_closeness = self.get_closeness_to_classes(obj.get_shape_features())
            class_id = self.get_closest_class(class_closeness)

            # if we already have a class for the object then we verify
            # that the object's sprite matches one of the K closests sprites
            # in our list of classified sprites.
            if (
                object_id in self.object_to_class_id.keys()
                and self.verify_object_class(class_closeness, obj)
                and class_id != self.DEFAULT_CLASS
            ):
                self._assign_class_to_object(obj, obj.class_id)
                class_object = self.classes[class_id]

            # If the object's class is not included in the classes of the k_closest_sprites
            # then we try to assign the closest sprite's class to the object.
            elif class_id != self.DEFAULT_CLASS:
                self._assign_class_to_object(obj, class_id)
                class_object = self.classes[class_id]

            # TODO: How do we actually end up in this case.
            # 1. No class assigned to sprite
            # 2. The object's class is not included in the top K closest sprites' classes
            # 2. No closest sprite (closer than 25)
            else:
                if verbose:
                    print "no sprite register and no record for object"
                self.create_class(obj.sprite_hash)
                self.mystery_objects.add(obj.id)

    def _assign_class_to_object(self, obj, class_id, enforce=False):
        """Assign a class to an object.

        Args:
            obj (Object): a custom Object.
            class_id (int): class id to be assigned.

        -----
        TODO: the case where we change the class for an object is not handled correctly.
        we have to delete the object from the other class.
        """
        def assign(class_id, obj):
            class_object = self.classes[class_id]
            obj.update_class_info(class_object)
            class_object.add_object(obj)
            self.object_to_class_id[obj.id] = obj.class_id

        # CASE 0: enforce
        if enforce:
            assign(class_id, obj)
        # CASE 1: unassigned object
        elif obj.class_id == self.DEFAULT_CLASS:
            assign(class_id, obj)
        # CASE 2: object with consistent class
        elif obj.class_id == class_id:
            assign(class_id, obj)
        # CASE 3: inconsistent class
        else:
            assign(obj.class_id, obj)
            # TODO:
            # It doesn't make sense to add information about the sprite and the view if
            # we are not sure what we are doing. We are probably better off omiting
            # this information.
            pass

    def _distance_to_class_threshold(self):
        """Get threshold for class closeness. Two standard deviations"""
        # HACK(GENERAL: Hard Coding -  should variate with screen size?)
        MIN_VALUE = 15
        threshold = MIN_VALUE
        if len(self.closest_class_distances) > 30:
            mean = np.mean(self.closest_class_distances)
            std = np.std(self.closest_class_distances)
            threshold = mean + std * 2
        return max(threshold, MIN_VALUE)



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
