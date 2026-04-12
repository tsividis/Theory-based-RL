"""
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library

# Third Party
from absl import app
from absl import flags
from absl import logging

# Local
from sah.ram_obs_trajectory_merger import merge_steps
from perception.conncomp.interpolation import generate_trajectories

FLAGS = flags.FLAGS


class Trajectory(object):
    """ """

    def __init__(self, INTERPOLATION_PARAMS):

        self.trajectory = []
        self.ram_trajectory = []  # TODO(JP): used for debugging but it's not really needed.

        self.interpolated_trajectory = []
        self.extrapolated_trajectory = []
        self.interpolated_and_extrapolated_trajectory = []
        self.sprite_cache = {}
        self.class_descriptions = {}

        self.last_ram_step = None
        self.last_observed_step = None

        self.frame_window = INTERPOLATION_PARAMS["frame_window"]
        self.extrapolation_max_steps = INTERPOLATION_PARAMS["extrapolation_max_steps"]
        self.interpolation_max_steps = INTERPOLATION_PARAMS["interpolation_max_steps"]
        self.composite_objects = {}

        self.detected_conditions = []
        self.metaperception = None

    # Gets
    def get_trajectory(self):
        return self.trajectory

    def get_ram_trajectory(self):
        return self.ram_trajectory

    def get_interpolated_trajectory(self):
        return self.interpolated_trajectory

    def get_extrapolated_trajectory(self):
        return self.extrapolated_trajectory

    def get_interpolated_and_extrapolated_trajectory(self):
        return self.interpolated_and_extrapolated_trajectory

    def get_class_descriptions(self):
        return self.class_descriptions

    def get_sprite_cache(self):
        return self.sprite_cache

    # Sets
    def set_ram_step(self, step):
        self.last_ram_step = step

    def set_obs_step(self, step):
        self.last_observed_step = step

    def set_detected_conditions(self, detected_conditions):
        self.detected_conditions = detected_conditions

    # Updates
    def update_sprite_cache(self, sprite_cache):
        self.sprite_cache.update(sprite_cache)

    def update_class_descriptions(self, class_descriptions):
        self.class_descriptions.update(class_descriptions)

    def set_metaperception(self, metaperception):
        self.metaperception = metaperception

    # Functions

    def is_empty(self):
        return self.trajectory is None or len(self.trajectory) < 1

    def simplify_step(self, step):
        return self.metaperception.simplify_step(step, None)

    def merge_ram_obs_trajectories(self):
        merged_step = merge_steps(
            self.last_observed_step,
            self.last_ram_step,
            self.sprite_cache,
            self.composite_objects
        )
        self.ram_trajectory.append(self.last_ram_step)
        simplified_step = self.simplify_step(merged_step)
        self.trajectory.append(simplified_step)

    def build_trajectories(self):
        trajectory_tail = self.trajectory[-self.frame_window:]

        # Get last frames of interpolation and extrapolations
        (
            interpolated_tail,
            extrapolated_tail,
            interpolated_extrapolated_tail,
        ) = generate_trajectories(
            trajectory_tail,
            self.extrapolation_max_steps,
            self.interpolation_max_steps,
            detected_conditions=self.detected_conditions
        )

        # Join updated frames with current frames
        interpolated_head = self.interpolated_trajectory[: -self.frame_window + 1]
        self.interpolated_trajectory = interpolated_head + interpolated_tail

        extrapolated_head = self.extrapolated_trajectory[: -self.frame_window + 1]
        self.extrapolated_trajectory = extrapolated_head + extrapolated_tail

        interpolated_extrapolated_head = self.interpolated_and_extrapolated_trajectory[
            : -self.frame_window + 1
        ]
        self.interpolated_and_extrapolated_trajectory = (
            interpolated_extrapolated_head + interpolated_extrapolated_tail
        )


def main(argv):
    raise NotImplementedError


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
