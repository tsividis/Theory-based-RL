
#####################
#                   #
#      IMPORTs      #
#                   #
#####################

from collections import Counter


# change working directort to one above
import os
os.chdir("/Users/j/repos/tbrl/VGTranspiler")

import cPickle as pickle
import pandas as pd
from scipy.spatial import distance
import numpy as np
import random
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
sns.set(style="whitegrid")
sns.color_palette("Paired")
# Local
from inference.detection_inference import rules_theory


#####################
#                   #
#       EMPA        #
#                   #
#####################

class Error(object):

    def __init__(self, observed, imagined, plan_id, max_step_executed, sah):
        self.observed = observed
        self.imagined = imagined
        self.timestep = observed["timestep"]
        self.sah = sah

        self.instance_position_errors = {}
        self.class_position_errors = {}
        self.class_position_mean_errors = {}
        self.class_instance_count = {}

        # object count errors
        self.appearance = []
        self.disappearance = []
        self.inexistence = []

        # other
        self.class_mismatch = []


        self.condition_overdetection = []
        self.condition_undetection = []

        self.effect_overdetection = []
        self.effect_undetection = []

        self.imagined_conditions = {}

        # init error value
        self.position_error = 0
        self.reward_error = 0
        self.object_count_error = 0
        self.event_count_error = 0

        self.plan_id = plan_id # TODO: missng from imagined state.
        self.max_step_executed = max_step_executed
        self.step_in_plan =  imagined["step_in_plan"]
        self.step_executed = self.step_in_plan > self.max_step_executed


        self.report = False
        self.report = self.eval()

    def get_data(self, game_name):
        rows = []
        for class_name, errors in self.class_position_errors.items():
            for e in errors:
                row = {
                    "game_name": game_name,
                    "timestep": self.timestep,
                    "class_name": class_name,
                    "step_in_plan": self.step_in_plan,
                    "step_executed": self.step_executed,
                    "error": e,
                }
                rows.append(row)
        return rows


    def eval(self):
        if self.observed["done"] == True:
            print "Episode finished"
            return False

        if self.imagined["valid"] == False:
            # print "Plan step outside initial episode"
            return False

        if self.observed["world_frozen"] == True:
            # print "World frozen"
            return False

        if self.observed["agent_frozen"] == True:
            # print "Agent frozen"
            return False



        self.eval_position_error(
            imagined_state=self.imagined["state"],
            observed_state=self.observed,
        )

        # id step oif plan was not executed
        if self.step_in_plan > self.max_step_executed:
            # self.class_position_errors.pop('500', 'No Key found')
            return True


        # self.eval_event_count_error()
        self.compute_error_metrics()
        self.imagined_conditions = self.imagined["state"]["ground_truth_conditions"]
        return True
        self.eval_reward_error(self)
        self.eval_object_count_error(self)
        self.eval_event_count_error(self)
        pass

    def get_position_error(self):
        """
        Returns the position error
        """
        self.position_error = np.mean(self.instance_position_errors.values())
        return self.position_error

    def get_class_position_error(self):
        """
        Returns the position error
        """
        for c, error_list in self.class_position_errors.items():
            self.class_position_mean_errors[c] = np.mean(error_list)
            self.class_instance_count[c] = len(error_list)
        return self.class_position_mean_errors

    def get_reward_error(self):
        """
        Returns the reward error
        """
        self.reward_error = 0 #random.randint(0, 5)
        return self.reward_error

    def get_object_count_error(self):
        """
        Returns the object count error
        """
        self.object_count_error  = abs(len(self.appearance)) + abs(len(self.disappearance))
        return self.object_count_error

    def get_event_count_error(self):
        """
        Returns the event count error
        """
        self.event_count_error = 0 #abs(len(self.condition_overdetection)) + abs(len(self.effect_overdetection))
        return self.event_count_error

    def eval_position_error(self, imagined_state, observed_state):
        """
        For each object in the state calculate the position error.
        """

        observed_instances = observed_state["instances"]
        imagined_instances = imagined_state["instances"]


        observed_and_imagined_instances = set(
            observed_instances.keys() + imagined_instances.keys()
        )

        for instance_id in observed_and_imagined_instances:
            exists_in_both_states = self.existence_check(
                observed_instances, imagined_instances, instance_id
            )
            if not exists_in_both_states:
                continue

            observed_class_name = observed_instances[instance_id]["name"]
            theory_class_name = imagined_instances[instance_id]["name"]

            consistent_class_in_both_states = self.class_check(
                observed_class_name, theory_class_name, instance_id
            )
            if not consistent_class_in_both_states:
                continue

            instance_position_delta = distance.euclidean(
                observed_instances[instance_id]["position"],
                imagined_instances[instance_id]["position"],
            )

            self.instance_position_errors[instance_id] = instance_position_delta
            if observed_class_name not in self.class_position_errors:
                self.class_position_errors[observed_class_name] = []
            self.class_position_errors[observed_class_name].append(instance_position_delta)

    def eval_event_count_error(self):
        """
        Evaluate the event count error.
        We want the difference in the detected and imagined events.
        """
        self.imagined_conditions = self.imagined["state"]["ground_truth_conditions"]
        imagined_conditions = self.imagined["state"]["ground_truth_conditions"]
        imagined_effects = self.imagined["state"]["ground_truth_effects"]

        observed_conditions = self.observed["detected_conditions"]
        observed_effects = self.observed["detected_effects"]

        for timestep, conditions in imagined_conditions.items():
            if len(conditions) == 0:
                continue

            print "---"
            print "timestep:", timestep

            for condition in conditions:
                print condition
                if condition not in self.sah[timestep]["detected_conditions"]:
                    print "condition not is detected"
                    self.condition_overdetection.append(condition)

            print self.sah[timestep]["detected_conditions"]

        # for timestep, effects in imagined_effects.items():
        #     if len(effects) == 0:
        #         continue

        #     print "---"
        #     print "timestep:", timestep

        #     for effect in effects:
        #         print effect
        #         if effect not in self.sah[timestep]["detected_effects"]:
        #             print "effect not is detected"
        #             self.effect_overdetection.append(effect)

        #     print self.sah[timestep]["detected_effects"]


        for condition in observed_conditions:
            if self.timestep not in imagined_conditions.keys() or imagined_conditions[self.timestep] == 0:
                self.condition_undetection.append(condition)
                continue

            print "---"
            print "timestep:", self.timestep
            if condition not in imagined_conditions[self.timestep]:
                self.condition_undetection.append(condition)
                print condition
                print imagined_conditions

        for effect in observed_effects:
            if self.timestep not in imagined_effects.keys() or imagined_effects[self.timestep] == 0:
                self.effect_undetection.append(effect)
                continue

            print "---"
            print "timestep:", self.timestep
            if effect not in imagined_effects[self.timestep]:
                self.effect_undetection.append(effect)
                print effect
                print imagined_effects

    def existence_check(self, observed_instances, theory_instances, instance_id):
        """Helper function that checks if an object (identified by instance_id) has the same
        status (existence) in two states.
        """
        exists_in_both_states = True

        # object exists in real_state but not in theory_state
        if (instance_id not in observed_instances) and (
            instance_id not in theory_instances
        ):
            self.inexistence.append(instance_id)
            exists_in_both_states = False

        if (instance_id not in observed_instances) and (
            instance_id in theory_instances
        ):
            self.disappearance.append(instance_id)
            exists_in_both_states = False

        if (instance_id in observed_instances) and (
            instance_id not in theory_instances
        ):
            self.appearance.append(instance_id)
            exists_in_both_states = False


        return exists_in_both_states

    def class_check(self, observed_class_name, theory_class_name, instance_id):
        consistent_class_in_both_states = True
        if observed_class_name != theory_class_name:
            self.class_mismatch.append(instance_id)
            consistent_class_in_both_states = False
        return consistent_class_in_both_states

    def compute_error_metrics(self):
        """Calculate the aggregation of the error metrics."""
        self.get_position_error()
        self.get_class_position_error()
        self.get_reward_error()
        self.get_object_count_error()
        self.get_event_count_error()

    def __repr__(self):
        msg = """
        <Error>
        timestep: {},
        plan_id: {},
        step_in_plan: {},
        position_error: {},
        reward_error: {},
        object_count_error: {},
        event_count_error: {}
        """.format(
            self.timestep,
            self.plan_id,
            self.step_in_plan,
            self.position_error,
            self.reward_error,
            self.object_count_error,
            self.event_count_error
        )
        return msg
