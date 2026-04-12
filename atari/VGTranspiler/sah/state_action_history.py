"""
state_action_history.py
-----
NOTE(JP): We can use a class to encapsulate SAH.
"""

# Standard library

# Third Party
from absl import app
from absl import logging
from absl import flags
import numpy as np
import cPickle as pickle
import os

# Local
from sah.trajectory_to_sah import convert_trajectory_into_sah
from sah.non_perceived_objects import (
    build_EOS_objects,
    build_zoc_object,
    build_si_boundaries_objects,
    build_freeway_objects,
)
from sah.class_profiler import ClassProfiler

FLAGS = flags.FLAGS


class StateActionHistory(object):
    def __init__(self, trajectory, STATE_ACTION_HISTORY_PARAMS):

        self.trajectory = trajectory
        self.class_profiler = ClassProfiler()
        self.object_classes = None

        self.update_window = STATE_ACTION_HISTORY_PARAMS["TRAJECTORY_UPDATE_WINDOW"]
        self.conditions_effects_update_window = STATE_ACTION_HISTORY_PARAMS[
            "CONDITIONS_EFFECTS_UPDATE_WINDOW"
        ]

        self.sah = []
        self.unfrozen_sah_steps = []
        self.interpolated_sah = []
        self.extrapolated_sah = []
        self.interpolated_and_extrapolated_sah = []

        self.is_agent_frozen = False
        self.is_world_frozen = False

        # Non perceived objects
        self.eos_objects = []
        self.si_boundaries = []
        self.freeway_objects = []
        self.zoc_object = None

    # Gets
    def get_sah(self):
        return self.sah

    def get_unfrozen_sah(self):
        return [
            self.sah[step] for step in self.unfrozen_sah_steps if step < len(self.sah)
        ]

    def get_interpolated_sah(self):
        return self.interpolated_sah

    def get_last_action(self):
        _, action = self.sah[-1]
        return action

    def get_interpolated_and_extrapolated_sah(self):
        return self.interpolated_and_extrapolated_sah

    def get_state(self):
        return self.sah[-1][0]

    def get_timestep(self):
        return self.get_state()["timestep"]

    def get_interpolated_state(self):
        return self.interpolated_sah[-1][0]

    def get_interpolated_and_extrapolated_state(self):
        return self.interpolated_and_extrapolated_sah[-1][0]

    def get_class_descriptions(self):
        class_descriptions = self.trajectory.get_class_descriptions()
        for c, desc in class_descriptions.iteritems():
            desc.update(self.class_profiler.get_class_profile(c))
        return class_descriptions

    def get_is_world_frozen(self):
        return self.is_agent_frozen

    def get_sprite_cache(self):
        return self.trajectory.get_sprite_cache()

    def get_trajectory(self):
        return self.trajectory.get_trajectory()

    def get_interpolated_trajectory(self):
        return self.trajectory.get_interpolated_trajectory()

    def get_extrapolated_trajectory(self):
        return self.trajectory.get_extrapolated_trajectory()

    def get_interpolated_and_extrapolated_trajectory(self):
        return self.trajectory.get_interpolated_and_extrapolated_trajectory()

    def get_non_perceived_objects(self):
        non_perceived_objects = []
        non_perceived_objects.extend(self.get_non_perceived_solid_objects())
        non_perceived_objects.extend(self.get_non_perceived_non_solid_objects())
        return non_perceived_objects

    def get_non_perceived_solid_objects(self):
        non_perceived_objects = []

        # Invisible objects that constrain the movement of the agent in SI.
        # NOTE(JP): We are not using this.
        if self.si_boundaries:
            non_perceived_objects.extend(self.si_boundaries)

        return non_perceived_objects

    def get_non_perceived_non_solid_objects(self):
        non_perceived_objects = []

        # End of screen objects
        non_perceived_objects.extend(self.eos_objects)

        # Proxy for overlap condition.
        # NOTE(JP): We are not keeping this, but it's activated as of now.
        if FLAGS.game_name == "Freeway" and self.freeway_objects:
            non_perceived_objects.extend(self.freeway_objects)

        # Zone of control
        # NOTE(JP): We are not using this.
        if self.zoc_object:
            non_perceived_objects.append(self.zoc_object)

        return non_perceived_objects

    def get_non_perceived_classes(self):
        return self.get_non_perceived_solid_classes().union(
            self.get_non_perceived_non_solid_classes()
        )
    def get_non_perceived_solid_classes(self):
        # TODO(JP): can I return a set or a list works?
        objects = self.get_non_perceived_solid_objects()
        solid_classes = set([obj["class_name"] for obj in objects])
        return solid_classes

    def get_non_perceived_non_solid_classes(self):
        # TODO(JP): can I return a set or a list works?
        objects = self.get_non_perceived_non_solid_objects()
        non_solid_classes = set([obj["class_name"] for obj in objects])
        return non_solid_classes

    # Sets
    def set_frozen_params(self, is_agent_frozen, is_world_frozen):
        self.is_agent_frozen = is_agent_frozen
        self.is_world_frozen = is_world_frozen

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes

    # Updates
    def update_sah_trajectories(self, label_to_hue):
        if not self.eos_objects:
            self.__init_eos_objects()

        # NOTE(Sergio) Turn off SI boundaries.
        # if not self.si_boundaries:
        #    self.__init_si_boundaries()

        if not self.freeway_objects:
            self.__init_freeway_objects()

        kwargs = {}
        kwargs["agent_frozen"] = self.is_agent_frozen
        kwargs["world_frozen"] = self.is_world_frozen
        kwargs["label_to_hue"] = label_to_hue
        kwargs["update_window"] = self.update_window
        kwargs["sprite_cache"] = self.get_sprite_cache()
        kwargs["non_perceived_objects"] = self.get_non_perceived_objects()

        self.sah = convert_trajectory_into_sah(
            self.get_trajectory(), self.sah, **kwargs
        )
        self.interpolated_sah = convert_trajectory_into_sah(
            self.get_interpolated_trajectory(), self.interpolated_sah, **kwargs
        )
        self.extrapolated_sah = convert_trajectory_into_sah(
            self.get_extrapolated_trajectory(), self.extrapolated_sah, **kwargs
        )
        self.interpolated_and_extrapolated_sah = convert_trajectory_into_sah(
            self.get_interpolated_and_extrapolated_trajectory(),
            self.interpolated_and_extrapolated_sah,
            **kwargs
        )

        self.class_profiler.ingest(self.get_interpolated_state())

        # NOTE(Sergio) Until class descriptions are fixed
        # NOTE(JP): Turn off
        # K = 250
        # if self.get_timestep() % K == 0 and self.get_timestep() > 1:
        #     self.dump(timestep=self.get_timestep(), n=K)

    def update_conditions_and_effects(self, detected_conditions, detected_effects):

        self.trajectory.set_detected_conditions(detected_conditions)

        action_histories = [
            self.sah,
            self.interpolated_sah,
            self.extrapolated_sah,
            self.interpolated_and_extrapolated_sah,
        ]

        detected_conditions_keys = set(detected_conditions.keys())
        detected_effects_keys = set(detected_effects.keys())

        for sah in action_histories:
            for state, action in sah[-self.conditions_effects_update_window:]:
                timestep = state["timestep"]
                state["detected_conditions"] = (
                    set(detected_conditions[timestep])
                    if timestep in detected_conditions_keys
                    else set()
                )
                state["detected_effects"] = (
                    set(detected_effects[timestep])
                    if timestep in detected_effects_keys
                    else set()
                )

    def update_unfrozen_sah(self, unfrozen_sah_timestep):
        self.unfrozen_sah_steps.append(unfrozen_sah_timestep)

    def add_object_to_sprite_cache(self, object):
        sprite_cache = self.get_sprite_cache()
        (x, y, w, h) = object["bounding_box"]
        sprite_cache[object["sprite_hash"]] = np.ones((h, w))

    def update_zoc_object(self):
        """Update the ZOC objects by:
        1. Obtaining the agent_class form the object_classes (object concept parser)
        2. Gets class information from the class_profiler
        3. In particular get the bounding_rectangle from the class_profiler
        4. Build the zoc_object
        5. Update the sprite_cache
        """

        # Get agent_class
        if self.object_classes and "agent_class" in self.object_classes:
            agent_class = self.object_classes["agent_class"]
            profiler = self.class_profiler.get_class_profiler()

            # Verify agent_cass is in profiler
            if agent_class in profiler:
                agent_data = profiler[agent_class]

                # Build ZOC Object
                agent_zoc_bounding_rect = agent_data["movement_bounding_rectangle"]
                self.zoc_object = build_zoc_object(agent_zoc_bounding_rect)

                # Update sprite cache
                self.add_object_to_sprite_cache(self.zoc_object)

    def __init_si_boundaries(self):
        # Getting si boundary objects
        self.si_boundaries = build_si_boundaries_objects()

        # Adding them to the sprite cache
        self.add_object_to_sprite_cache(self.si_boundaries[0])

    def __init_freeway_objects(self):
        # Getting si boundary objects
        self.freeway_objects = build_freeway_objects()

        # Add objets' sprites to the sprite cache.
        self.add_object_to_sprite_cache(self.freeway_objects[0])

    # EOS
    def __init_eos_objects(self):
        trajectory = self.trajectory.get_trajectory()
        if trajectory:
            step = trajectory[-1]
            w, h = step["width"], step["height"]
            self.eos_objects = build_EOS_objects(w, h)

            # Addind eos objects to sprite cache
            for eos_object in self.eos_objects:
                self.add_object_to_sprite_cache(eos_object)

    def dump(self, timestep, n):
        """Dump the current SAH"""
        # Create the directory
        outpath = "experiments/{}/{}/{}/{}/model_mismatch_data_{}/sah/".format(
            FLAGS.env,
            FLAGS.game_name,
            FLAGS.date,
            FLAGS.experiment_id,
            FLAGS.experiment_id,
        )

        if not os.path.exists(outpath):
            os.makedirs(outpath)

        with open(outpath + "sah_{}_{}.p".format(timestep, FLAGS.experiment_id), "wb") as f:
            pickle.dump(self.interpolated_and_extrapolated_sah[-n:], f)




def main(argv):
    raise NotImplementedError


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
