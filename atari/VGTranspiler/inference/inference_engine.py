"""
inference_engine.py
-----
Contains wrapper for inference module.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict
import random

# Third Party
from absl import app
from absl import flags
from absl import logging
import copy

# Local
from detection_engine import (
    run_event_detectors,
)
from inference.load_theory import update_missing_classes_in_theory
from model_learner import (
    ModelLearner,
)
from object_properties_inference.property_detector import PropertyDetector
from inference.detection_inference.util import ObjectClass
from inference.detection_inference.rules_theory import Condition_Repr, Effect_Repr
from tests.profiling.profile import log

FLAGS = flags.FLAGS

#####################
#                   #
#  InferenceEngine  #
#                   #
#####################


class InferenceEngine(object):
    """Inference wrapper."""

    def __init__(
        self,
        game,
        metacontroller,
        frames_per_action,
        model_learner_parameters,
        property_detector_parameters,
        bootstrap_steps,
        state_action_history,
    ):
        # config
        # -----
        self.bootstrap_steps = bootstrap_steps
        self.rule_learning_cooldown = model_learner_parameters["recalculate_steps"]

        # state values
        # ------
        self.game = game
        self.model_learner_parameters = model_learner_parameters
        self.property_detector_parameters = property_detector_parameters
        self.classes_to_include_in_controller_search = []
        self.timestep = 0
        self.rules = []
        self.explain_all = False
        self.filter_conditions = True
        self.filter_effects = True

        # Property Detector
        self.property_detector = None
        self.pd_theory = None
        self.is_property_detector_initialized = False

        # Model Learner
        self.best_theory = None
        self.filtered_composite_rank = defaultdict(lambda: 0)
        self.scored_explanations = []

        self.detected_conditions = defaultdict(list)
        self.full_detected_conditions = defaultdict(list)
        self.detected_effects = defaultdict(list)

        # Metacontroller
        self.metacontroller = metacontroller
        self.time_elapsed = 0
        self.object_classes = {}
        self.rerun_pairs = set()

        self.learned_rules = set()
        self.NEW_EPISODE_INFERENCE_COOLDOWN = model_learner_parameters[
            "NEW_EPISODE_INFERENCE_COOLDOWN"
        ]
        self.inference_cooldown = self.NEW_EPISODE_INFERENCE_COOLDOWN
        self.count_cs_reruns = 0

        # State Action History
        self.state_action_history = state_action_history

    def get_solid_classes(self):
        if self.property_detector is None:
            return []
        return self.property_detector.get_solid_classes()

    def ingest(
        self,
        done,
        action_cooldown=0,
        object_classes={},
    ):
        """Process a single (state, action) game step.

        Identify in which inference stage we are currently on: boostrap, initialization,
        and base case.

        Args:
            done(bool): whether or not the episode finished.
            action_cooldown
            object_classes
        """

        def is_bootstrap():
            return self.state_action_history.get_timestep() < self.bootstrap_steps

        def is_initialize_step(timestep):
            return timestep == self.bootstrap_steps

        if done:
            self.inference_cooldown = self.NEW_EPISODE_INFERENCE_COOLDOWN
        else:
            self.inference_cooldown -= 1

        self.interpolated_sah = self.state_action_history.get_interpolated_sah()
        self.interpolated_and_extrapolated_sah = (
            self.state_action_history.get_interpolated_and_extrapolated_sah()
        )

        is_agent_frozen = self.state_action_history.get_is_world_frozen()
        state = self.state_action_history.get_interpolated_state()
        real_timestep = self.state_action_history.get_timestep()
        self.sprite_cache = self.state_action_history.get_sprite_cache()

        if is_bootstrap():
            pass
        elif is_initialize_step(real_timestep):
            log("updating model...")
            self.init_property_detection(object_classes)
            self.run_rule_learning()
        else:
            self.run_event_detection()
            logging.info("TIMESTEP: {}".format(real_timestep))
            if self.inference_cooldown < 0:
                if not is_agent_frozen:
                    self.run_property_detection(object_classes)
                # do rule learning every recalculate_steps and everytime we plan
                if action_cooldown == 0 or self.rule_learning_cooldown == 0:
                    self.run_rule_learning()
                elif self.rule_learning_cooldown > 0:
                    self.rule_learning_cooldown -= 1
            else:
                logging.info(
                    "[DEBUG] New episode inference cooldown: {}".format(
                        self.inference_cooldown
                    )
                )

        perception_updated_theory = update_missing_classes_in_theory(
            self.best_theory, state
        )
        self.best_theory = perception_updated_theory

    def init_property_detection(self, object_classes):
        """Run property detection every event_detection_batch_size timestep."""

        # Save previously learned rules
        self.rules = (
            self.best_theory.game_desc["descriptions"]["rules"]
            if self.best_theory is not None
            else []
        )

        # Running event detection
        (
            self.detected_conditions,
            self.detected_effects,
            self.velocity_adjustment_list,
        ) = run_event_detectors(
            self.interpolated_and_extrapolated_sah,
            self.metacontroller.controller_consistency.delta_timesteps_to_classes,
            self.object_classes,
            sprite_cache=self.sprite_cache,
            detected_conditions=self.detected_conditions,
            detected_effects=self.detected_effects,
        )

        self.full_detected_conditions = copy.deepcopy(self.detected_conditions)
        class_descriptions = self.state_action_history.get_class_descriptions()

        # run Property Detection
        self.property_detector = PropertyDetector(
            sah_object=self.state_action_history,
            class_descriptions=class_descriptions,
            detected_conditions=self.full_detected_conditions,
            recalculate_steps=self.property_detector_parameters["recalculate_steps"],
            effective_evidence_window=self.property_detector_parameters["effective_evidence_window"],
            min_new_effective_evidence=self.property_detector_parameters["min_new_effective_evidence"],
            object_classes=self.object_classes,
            class_ids=self.classes_to_include_in_controller_search,
            best_theory=self.best_theory,
            metacontroller=self.metacontroller,
        )

        # HACK(JP):  Don't run in initialization when a theory is loaded it will replace it.
        # if not FLAGS.load_theory:
        #    new_theory = self.property_detector.recalculate()
        #    self.property_detector.update_best_theory(new_theory)

        # Run property detection when initialized
        self.property_detector.run_inference()
        self.update_best_theory(self.property_detector.best_theory)

    def run_rule_learning(self):
        """Run event detection on complete State Action History (SAH) up to this point.

        TODO(JP): We are currently adding the new found rules to the theory which is allows us
        to keep the hard coded rules around. But I suspect this won't be the case at some
        point. A rule that made sense at some point may be discarded.
        """

        def atleast_one_dynamic_class(condition):
            try:
                class_1, class_2 = [param.class_name for param in condition.params]
                class_1_desc = [
                    c
                    for c in self.best_theory.game_desc["descriptions"]["classes"]
                    if c["name"] == class_1
                ][0]
                class_2_desc = [
                    c
                    for c in self.best_theory.game_desc["descriptions"]["classes"]
                    if c["name"] == class_2
                ][0]
                return (
                    class_1_desc["props"]["body"]["name"] == "Dynamic"
                    or class_2_desc["props"]["body"]["name"] == "Dynamic"
                )
            except Exception as e:
                logging.error("Exception: {}".format(e))
                return False

        self.run_event_detection()

        # Remove PhysicsCollisions and Collisions between two Static objects
        dc_clone = copy.deepcopy(self.detected_conditions)
        for t, conditions in dc_clone.iteritems():
            dc = dc_clone[t]

            # Remove physics collisions
            # pick only collisions where at least one class is dynamic
            dc = [
                c
                for c in dc
                if (c.name != "PhysicsCollision" and atleast_one_dynamic_class(c))
            ]
            self.detected_conditions[t] = dc
        del dc_clone

        self.reset_rule_learning_cooldown()

        # HACK(JP): Turn-off ghost hack.
        # final_step = max(self.detected_conditions.keys())
        # initial_step = 0
        # for timestep in range(initial_step, final_step):
        #     if random.randint(1, 40) == 1:
        #         obj1 = {"class_name": '600', "id": '-112341'}
        #         obj2 = {"class_name": '800', "id": '-212341'}

        #         cond = Condition_Repr(
        #             "Collision", sorted([ObjectClass(obj1), ObjectClass(obj2)])
        #         )
        #         eff = Effect_Repr("Reward", [(600)])

        #         self.detected_conditions[timestep].append(cond)
        #         self.detected_effects[timestep].append(eff)

        # Run event detection: Full trace.
        model_learner = ModelLearner()
        model_learner.ingest(self.detected_conditions, self.detected_effects)
        rules = model_learner.get_learned_rules_in_vgdl()
        self.best_theory.game_desc["descriptions"]["rules"] = rules
        self.scored_explanations = model_learner.get_scored_explanations()

    def get_rules(self):
        return self.learned_rules

    def get_ranked_learned_rules(self):
        """Returns an ordered list of learned rules and their score."""
        return self.scored_explanations

    def reset_rule_learning_cooldown(self):
        self.rule_learning_cooldown = self.model_learner_parameters["recalculate_steps"]

    def run_property_detection(self, object_classes):
        """Take a step in property detector."""

        state, action = self.interpolated_sah[-1]
        class_descriptions = self.state_action_history.get_class_descriptions()
        self.property_detector.set_class_descriptions(class_descriptions)
        self.property_detector.detected_conditions = self.full_detected_conditions

        # The property detector step not always results in a new theory.
        new_theory = self.property_detector.run_object_properties_inference(
            state, action, object_classes
        )

        self.update_best_theory(new_theory)

    def get_theory(self):
        """Get best learned Theory."""
        return self.best_theory

    def update_best_theory(self, theory):
        self.best_theory = theory

    def run_event_detection(self):
        """Run event detection on the lastest (WINDOW_SIZE) observations in the SAH.

        This function updates the global data structures that contain conditions and
        effects with the events detected in the window.
        """

        (
            detected_conditions,
            detected_effects,
            velocity_adjustment_list,
        ) = run_event_detectors(
            self.interpolated_and_extrapolated_sah,
            self.metacontroller.controller_consistency.delta_timesteps_to_classes,
            self.object_classes,
            sprite_cache=self.sprite_cache,
            detected_conditions=self.detected_conditions,
            detected_effects=self.detected_effects,
        )
        self.update_detected_conditions(detected_conditions)
        self.update_detected_effects(detected_effects)

        # NOTE(JP): Uncomment section for debugging.
        """
        from pprint import pprint
        logging.info("^" * 50)
        logging.info("Detected conditions timesteps:")
        final_step = max(self.full_detected_conditions.keys())
        initial_step = max(0, final_step - 150)
        for timestep in range(initial_step, final_step):
            logging.info(timestep, self.full_detected_conditions[timestep])

        logging.info("Detected effects timesteps:")
        final_step = max(self.detected_effects.keys())
        initial_step = max(0, final_step - 150)
        for timestep in range(initial_step, final_step):
            logging.info(timestep, self.detected_effects[timestep])
        """

    def update_detected_conditions(self, detected_conditions):

        update_window = self.state_action_history.conditions_effects_update_window

        final_step = max(detected_conditions.keys())
        initial_step = max(0, final_step - update_window)
        for timestep in range(initial_step, final_step):
            if timestep in detected_conditions:
                conditions = detected_conditions[timestep]
                self.detected_conditions[timestep] = conditions
                self.full_detected_conditions[timestep] = conditions

    def update_detected_effects(self, detected_effects):

        update_window = self.state_action_history.conditions_effects_update_window
        detected_effects_keys = set(self.detected_effects.keys())

        final_step = max(detected_effects.keys())
        initial_step = max(0, final_step - update_window)
        for timestep in range(initial_step, final_step):
            if timestep in detected_effects:
                effects = detected_effects[timestep]
                if timestep in detected_effects_keys and len(effects) != 0:
                    self.detected_effects[timestep] = list(
                        set(self.detected_effects[timestep]).union(set(effects))
                    )
                else:
                    self.detected_effects[timestep] = list(effects)

    def get_effects_in_timestep(self, timestep):
        if timestep not in self.detected_effects.keys():
            return ["empty"]
        return self.detected_effects[timestep]

    def get_conditions_in_timestep(self, timestep):
        if timestep not in self.detected_conditions.keys():
            return ["empty"]
        return self.detected_conditions[timestep]

    def set_object_classes(self, object_classes):
        self.object_classes = object_classes
        self.property_detector.set_object_classes(object_classes)


#####################
#                   #
#       Test        #
#                   #
#####################


def main(argv):
    raise NotImplementedError


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
