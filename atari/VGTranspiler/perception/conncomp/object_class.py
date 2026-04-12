"""
object_class.py
-----
This class is used as a container to store information that describes a derived
object-class proposed by the class manager.

Considerations:

TODO:
1. Clean dependencies.
2. Improve and correct the name of some of the functions.
3. It would be very useful if we could visualize the most common sprite for each of
the classes. For this we need a MAP that takes us from string sprites to np.array.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict, Counter
from math import ceil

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

FLAGS = flags.FLAGS

#####################
#                   #
#   Object Class    #
#                   #
#####################


class ObjectClass(object):
    """
    A class for representing a single kind (aka class) of object identified during
    the object tracking process.

    Attributes:
        tracker (obj): tracker class that contains global information related to object tracking.
        id (int): class id.
        creation_timestep (int): frame number where class was created.
        object (set):
        sprites (set):
        sprite_counter (Counter):
        views (list):
        moving_views (list):
        principal_shape_feature_vectors (set):
        num_std (int): number of standard deviations that determine bounds.
    """

    def __init__(self, id, tracker):
        self.tracker = tracker
        self.id = id
        self.creation_timestep = self.tracker.timestep
        self.most_common_color = (255.0, 255.0, 255.0)
        # self.objects = set()
        # self.sprites = set()
        self.sprite_counter = Counter()
        self.views = []
        self.moving_views = []
        self.principal_shape_feature_vectors = set() # TODO: change name to principal_shape_features
        self.num_std = self.tracker.CLASS_REJECTION_STDS
        self.ub = np.ones(17) * 999999
        self.lb = np.ones(17) * -999999
        self.subclasses = {}
        self.subclass_count = 1
        self.moves = False
        self.moving_cooldowns = set()
        self.moving_cooldowns_counter = Counter()
        self.movement_counter = Counter()
        self.MIN_SPRITE_APPEARANCE_SHARE = tracker.MIN_SPRITE_APPEARANCE_SHARE
        self.MIN_SPRITE_INTERNAL_SHARE = tracker.MIN_SPRITE_INTERNAL_SHARE
        self.timesteps_where_class_was_present = set()
        self.perc_class_presence_in_game = 1.0
        self.color_counter = {}

    # Public
    # -----

    def add_object(self, obj):
        """Add object information to stats repositories.
        ----

        TODO: change name to save_object_information
        """
        # self.objects.add(obj.id)
        self.sprite_counter[obj.sprite_hash] += 1
        self.save_view(obj)
        self.update_moving_cooldowns(obj)
        self.update_moves(obj)

    def save_view(self, obj):
        """Add object view to storeage for calculating distributional criterion.

        Args:
            obj (Object): a custom Object.
        """
        MOVEMENT_EPSILON = 1
        view = obj.get_enhanced_features()
        self.update_color_counter(view)
        self.views.append(view)
        if (
            abs(obj.velocity[0]) >= MOVEMENT_EPSILON
            or abs(obj.velocity[1]) >= MOVEMENT_EPSILON
        ):
            self.moving_views.append(view)
        self.timesteps_where_class_was_present.add(self.tracker.timestep)

    def update_color_counter(self, view):
        rgb_code = tuple(view[7:10])
        if rgb_code in self.color_counter:
            self.color_counter[rgb_code] += 1
        else:
            self.color_counter[rgb_code] = 1

    def update(self, global_sprite_counter):
        """Internal class update.

        This update is meant to handle the things that a class must update after a
        frame is processed.
        """
        self.update_principal_shape_feature_vectors(global_sprite_counter)
        self.update_bounds()
        self.update_most_common_color()
        if self.tracker.timestep > FLAGS.class_burn:
            self.perc_class_presence_in_game = len(self.timesteps_where_class_was_present) * 1.0 / (self.tracker.timestep - FLAGS.class_burn)

    def get_subclass(self, sprite_hash):
        """DEPRECATED"""
        if sprite_hash in self.subclasses.keys():
            return self.subclasses[sprite_hash]

        # No sublass id associated with this sprite.
        self.subclasses[sprite_hash] = "{}.{}".format(self.id, self.subclass_count)
        self.subclass_count += 1
        return self.subclasses[sprite_hash]

    def describe(self):
        """Get a dictionary with relevant information for inference.
        """
        desc = {
            "cooldown_params": self.moving_cooldowns,
            "cooldown_counter": self.moving_cooldowns_counter,
            "shape_name": "rect", # TODO(JP): eventually
            "moves": self.moves,
            "perc_class_presence_in_game": self.perc_class_presence_in_game,
        }
        return desc

    # Private
    # -----

    def update_principal_shape_feature_vectors(self, global_sprite_counter):
        """Iterate over sprite counter and decide which sprites will be part of the class.
        TODO: change name use 'principal shape features' in name.
        """
        # logging.info("^"*50)
        # logging.info("CLASS: {}".format(self.id))
        # logging.info("update_principal_shape_feature_vectors")
        # logging.info("^"*50)
        self.principal_shape_feature_vectors = set()
        ordered_sprites = self.sprite_counter.most_common()
        for sprite_hash, sprite_count in ordered_sprites:
            if self.is_sprite_principal(sprite_hash, sprite_count, global_sprite_counter):
                self.principal_shape_feature_vectors.add(sprite_hash)
        # logging.info("Number of pincipal shape features: {}".format(len(self.principal_shape_feature_vectors)))

    def is_sprite_principal(self, sprite_hash, sprite_count, global_sprite_counter):
        """Determine whether sprite is principal to class.

        Criteria to decide:
            1. Min count to be relevant.
            2. Class contains majority of sprite appearances.
        """
        min_count_to_be_relevant = max(1, ceil(sum(self.sprite_counter.values()) * self.MIN_SPRITE_INTERNAL_SHARE))
        is_sprite_share_relevant_in_class = sprite_count >= min_count_to_be_relevant
        class_contains_majority_of_sprite_appearance = sprite_count > global_sprite_counter[sprite_hash] * self.MIN_SPRITE_APPEARANCE_SHARE

        # logging.info("-"*15)
        # logging.info("Sprite count: {}".format(sprite_count))

        # logging.info("min_count_to_be_relevant: {}".format(min_count_to_be_relevant))
        # logging.info("is_sprite_share_relevant_in_class: {}".format(is_sprite_share_relevant_in_class))

        # logging.info("Total sprites in global sprite counter: {}".format(sum(global_sprite_counter.values())))
        # logging.info("Global count for sprite: {}".format(global_sprite_counter[sprite_hash]))
        # logging.info("Required to have majority: {}".format(global_sprite_counter[sprite_hash] * self.MIN_SPRITE_APPEARANCE_SHARE))
        # logging.info("class_contains_majority_of_sprite_appearance: {}".format(class_contains_majority_of_sprite_appearance))

        if class_contains_majority_of_sprite_appearance and is_sprite_share_relevant_in_class:
            return True

        return False

    def update_bounds(self):
        """Compute distributional bounds for class.
        """
        MIN_VIEWS = 30
        if len(self.moving_views) >= MIN_VIEWS:
            self.mean = np.mean(self.moving_views, axis=0)
            self.std = np.std(self.moving_views, axis=0)
            self.ub = self.mean + self.std * self.num_std
            self.lb = self.mean - self.std * self.num_std

    def update_most_common_color(self):
        """Update the color that identifies the class.

        It would also make sense to keep the most common colors while we are developing.
        """
        if self.views:
            # get color triplets
            all_rgb_codes = [view[7:10] for view in self.views]

            # get  most common color for objects assigned to this class.
            max_count, most_comon_color = -1, ''
            for key, count in self.color_counter.items():
                if count > max_count:
                    most_comon_color = key
                    max_count = count
            self.most_common_color = most_comon_color

    def update_moving_cooldowns(self, obj):
        """Update moving cooldown for class with object's observed cooldowns.
        TODO:  change name to update cooldown
        """
        self.moving_cooldowns.update(obj.get_set_steps_since_last_moved())
        self.moving_cooldowns_counter[obj.get_steps_since_last_moved()] += 1

    def update_moves(self, obj):
        """
        We could decide a class moves following a distributional criteria. For now, if
        there as an object that moves in the class then the class is dynamic rather than
        static.
        """
        self.moves |= obj.moved
        # TODO(JP): need to reconsider movement epsilon in object before using block below.
        self.movement_counter[obj.moved] += 1
        self.moves |= self.movement_counter.most_common(1)[0][0]

    def compute_object_shape_distance(self, object_shape_features):
        """Shape distance between object and class feature vectors.

        Arguments:
            object_shape_features (ndarray): 1D array that contains an object's shape features.

        Returns:
            float: euclidean distance between shape vectors.

        TODO: change name compute_object_shape_distance_to_class
        """
        v_shape_features = np.array(object_shape_features).reshape(1, len(object_shape_features))
        norm_object_features = self.tracker.object_matcher.normalize_shape_features(v_shape_features)
        norm_shape_features = self.tracker.object_matcher.normalize_shape_features(np.array(list(self.principal_shape_feature_vectors)))
        # compute euclidean distance between views
        distance = np.linalg.norm(norm_object_features - norm_shape_features, axis=1)
        return distance

    def __repr__(self):
        """Print information."""
        msg = """
        <ObjectClass>
        id:{},
        creation_timestep: {},
        color: {},
        number of shape features: {},
        number of views: {},
        moves: {},
        movement counter: {},
        moving_cooldowns: {},
        """.format(
            self.id,
            self.creation_timestep,
            self.most_common_color,
            # len(self.objects),
            # len(self.sprites),
            len(self.principal_shape_feature_vectors),
            len(self.views),
            self.moves,
            self.movement_counter,
            self.moving_cooldowns,
        )
        return msg


"""
TODO:

How to use
-----
    >>> python perception/conncomp/object_class.py
"""


def main(argv):
    print "Hi"


if __name__ == "__main__":
    app.run(main)
