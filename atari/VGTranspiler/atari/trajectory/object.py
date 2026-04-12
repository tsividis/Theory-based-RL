"""
object.py
-----
A container for objects that have been decoded from RAM state.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter

# Third party
import numpy as np
from pprint import pprint

#####################
#                   #
#      Object       #
#                   #
#####################

class Object(object):
    """A class that handles instance creation from atari's decoded RAM states.
    """

    def __init__(self, object_id, class_id, bb, timestep, screen_size=(210, 160)):
        self.id = object_id
        self.class_id = class_id
        self.screen_size = screen_size
        self.screen_height, self.screen_width = self.screen_size
        self.centroid = np.zeros(2)
        self.velocity = np.zeros(2)
        self.mean_velocity = np.zeros(2)
        self.acceleration = np.zeros(2)
        self.bb = bb
        self.bounding_box = None
        self.sprite = None
        self.sprite_hash = None
        self.orientation = 0
        self.creation_timestep = timestep
        self.age = 0
        self.last_move_timestep = 0
        self.last_seen_timestep = 0
        self.steps_since_last_moved = 0
        self.steps_since_last_seen = 1
        self.counter_steps_since_last_moved = Counter()
        self.velocity_history = []
        self.direction = "RIGHT"
        self.moved = False
        self.update(bb, timestep)

        self.decelerations_x = 0
        self.decelerations_y = 0
        self.max_velocity_x = 0.0
        self.max_velocity_y = 0.0

        self.enough_evidence_to_extrapolate_in_collision = False

    def set_sprite(self, sprite):
        self.sprite = sprite

    def set_sprite_hash(self, sprite_hash):
        self.sprite_hash = sprite_hash

    def get_sprite(self):
        if self.sprite is not None:
            return self.sprite
        elif self.bounding_box is not None:
            return np.ones((self.bounding_box[3], self.bounding_box[2])) * 255.
        else:
            return None

    def get_sprite_hash(self):
        if self.sprite_hash is not None:
            return self.sprite_hash
        elif self.bounding_box is not None:
            return (self.bounding_box[2], self.bounding_box[3])
        else:
            return None

    def update(self, bb, timestep):
        self.timestep = timestep
        self.steps_since_last_seen = timestep - self.last_seen_timestep
        self.last_seen_timestep = self.timestep
        self.age = self.timestep - self.creation_timestep
        self._update_bounding_box(bb)
        self._update_centroid(bb)

        if self.age > 1:
            self._update_velocity(
                self.centroid, self.last_centroid, self.steps_since_last_seen)
            self._update_mean_velocity(self.velocity)
            self._update_acceleration(self.last_velocity, self.velocity)
            self._update_movement_direction(self.velocity)
            self._update_movement_along_axis(self.centroid_delta)
            self._update_steps_since_last_moved(timestep, self.last_move_timestep)

    def _update_bounding_box(self, bb):
        self.bounding_box = np.array([bb[0], bb[1], bb[2], bb[3]])

    def _update_centroid(self, bb):
        self.last_centroid = np.copy(self.centroid)
        self.centroid = np.array(bb.center)

    def _update_velocity(self, centroid, last_centroid, steps_since_last_seen):
        self.centroid_delta = centroid - last_centroid
        self.last_velocity = np.copy(self.velocity)
        self.velocity = self.centroid_delta / float(steps_since_last_seen)
        # NOTE(JP): coordinate system in images is inverse to what we expect.
        self.velocity[1] *= -1.
        self.velocity_history.append(self.velocity)

        velocity_magnitude_x = abs(self.velocity[0])
        velocity_magnitude_y = abs(self.velocity[1])

        if velocity_magnitude_x > self.max_velocity_x:
            self.max_velocity_x = velocity_magnitude_x
        if velocity_magnitude_y > self.max_velocity_y:
            self.max_velocity_y = velocity_magnitude_y

    def _update_mean_velocity(self, velocity):
        velocities = []
        right = velocity[0] > 0
        up = velocity[1] > 0
        CONSIDER_STEPS = 10 # HACK(JP): move to params
        steps_to_consider = min(len(self.velocity_history), CONSIDER_STEPS)

        for v in self.velocity_history[-steps_to_consider:]:

            is_zero_x_direction = (v[0] == 0) or (velocity[0] == 0)
            same_x_direction = (right and v[0] > 0) or (not right and v[0] < 0)

            is_zero_y_direction = (v[1] == 0) or (velocity[1] == 0)
            same_y_direction = (up and v[1] > 0) or (not up and v[1] < 0)

            if is_zero_x_direction or same_x_direction:
                if is_zero_y_direction or same_y_direction:
                    velocities.append(v)

        # assert len(velocities) > 0, "empty: {} and {}".format(self.velocity_history[-steps_to_consider:], self.interpretable_velocity)
        if len(velocities) > 0:
            self.mean_velocity = np.mean(velocities, axis=0)
        self.enough_evidence_to_extrapolate_in_collision = False if len(velocities) <= 4 else True

    def _update_acceleration(self, last_velocity, velocity):
        self.acceleration = last_velocity - velocity

        acc_x = abs(self.last_velocity[0]) - abs(self.velocity[0])
        acc_y = abs(self.last_velocity[1]) - abs(self.velocity[1])
        self.decelerations_x = acc_x if acc_x < 0 else 0
        self.decelerations_y = acc_y if acc_y < 0 else 0

    def _update_movement_direction(self, velocity):
        """Update moving direction.
        """
        v = np.copy(velocity)
        idx = np.argmax([abs(v[0]), abs(v[1])])
        weak_idx = 0 if idx == 1 else 1
        v[weak_idx] = 0.

        if idx == 0 and v[0] > 0:
            self.direction = "RIGHT"
        elif idx == 0 and v[0] < 0:
            self.direction = "LEFT"
        elif idx == 1 and v[1] > 0:
            self.direction = "UP"
        elif idx == 1 and v[1] < 0:
            self.direction = "DOWN"
        else:
            self.direction ="NONE"

        self.walking_direction = self.direction

    def _update_movement_along_axis(self, centroid_delta):
        """Update indicators of object movement.
        """
        moved_along_x = abs(centroid_delta[0]) >= 1
        moved_along_y = abs(centroid_delta[1]) >= 1
        self.moved = moved_along_x or moved_along_y

    def _update_steps_since_last_moved(self, timestep, last_move_timestep):
        steps = timestep - last_move_timestep - 1
        self.steps_since_last_moved = steps if steps >= 0 else 0
        if self.moved:
            if self.steps_since_last_moved not in self.counter_steps_since_last_moved:
                self.counter_steps_since_last_moved[self.steps_since_last_moved] = 0
            self.counter_steps_since_last_moved[self.steps_since_last_moved] += 1
            self.last_move_timestep = timestep

    def get_info_dict(self):
        return {
            "id": self.id,
            "class_id": self.class_id,
            "velocity": self.velocity,
            # "segmented_image": self.create_segmented_image(),
            "sprite_within_bounding_box": self.get_sprite(),
            "centroid": self.centroid,
            "bounding_box": self.bounding_box,
            "sprite_hash": self.get_sprite_hash(),
            #"shape_mask": np.ones((self.bounding_box[3], self.bounding_box[2])),
            "walking_direction": self.direction,
            "direction": self.direction,
            "orientation": self.orientation,
            "steps_since_last_moved": self.steps_since_last_moved,
            "moved": self.moved,
            "acceleration": self.acceleration,
            "mean_velocity": self.mean_velocity,
            "enough_evidence_to_extrapolate_in_collision": self.enough_evidence_to_extrapolate_in_collision,
            "interpretable_velocity": self.velocity,
            'age': self.age,
            "area_anomaly": False,
            "deceleration": np.array([self.decelerations_x, self.decelerations_y]),
            "max_velocity": np.array([self.max_velocity_x, self.max_velocity_y]),
            "timestep": self.timestep
        }

    def create_segmented_image(self):
        img = np.zeros(self.screen_size, dtype=np.float32)
        if all(self.centroid > 0):
            x, y, w, h = self.bounding_box
            # TODO(JP): What is the explanation behind needing this displacement?
            img[y - 1 : y - 1 + h, x - 1 : x - 1 + w] = 255.
        return img

    def recenter(self, size, bb):
        """Deprecated
        """
        w, h = size
        bb = bb.copy()
        cx, cy = bb.center
        bb.center = (cx, h - cy)
        bb.move_ip(-w/2, h/2)
        pass

    def __repr__(self):
        """Print information.
        """
        return """
        <Object>
        id:{},
        class: {},
        creation_timestep:{},
        centroid:{},
        velocity:{},
        bounding_box:{},
        last_seen_timestep: {},
        counter_steps_since_last_moved: {}
        """.format(
            self.id,
            self.class_id,
            self.creation_timestep,
            self.centroid,
            self.velocity,
            self.bounding_box,
            self.last_seen_timestep,
            self.counter_steps_since_last_moved.most_common(),
        )

def main():
    pass

if __name__ == "__main__":
    main()