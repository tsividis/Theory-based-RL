#####################
#                   #
#      IMPORTs      #
#                   #
#####################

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
#     Functions     #
#                   #
#####################

def mean_position_error(errors):
    return sum([e.position_error for e in errors]) / len(errors)

def mean_position_error(errors):
    return sum([e.position_error for e in errors]) / len(errors)

def mean_reward_error(errors):
    return sum([e.reward_error for e in errors]) / len(errors)

def mean_object_count_error(errors):
    return sum([e.object_count_error for e in errors]) / len(errors)

def mean_event_count_error(errors):
    return sum([e.event_count_error for e in errors]) / len(errors)

def mean_step_in_plan(errors):
    return sum([e.step_in_plan for e in errors]) / len(errors)

def mean_class_error(errors, c):
    """
    We are weighing each timestep equivalently independent of the number of objects in the timeste.
    """
    error_count = 0.0
    error_sum = 0.0
    for e in errors:
        if c not in e.class_position_mean_errors.keys():
            continue
        error_count += 1.0
        error_sum += e.class_position_mean_errors[c]
    if error_count == 0:
        return 0.0
    return (error_sum * 1.0) / (error_count)

def compute_counts(errors, c):
    """
    We are weighing each timestep equivalently independent of the number of objects in the timeste.
    """
    count = 0.0
    cum = 0.0
    for e in errors:
        if c not in e.class_instance_count.keys():
            continue
        cum += e.class_instance_count[c]
        count += 1.0
    if count == 0:
        return 0.0
    return cum / count

#####################
#                   #
#       EMPA        #
#                   #
#####################

class ExperimentError(object):
    def __init__(
        self,
        outpath,
        version,
        game_name,
        experiment_id,
    ):
        self.outpath = outpath
        self.version = version
        self.game_name = game_name
        self.experiment_id = experiment_id

        self.timestep_to_errors = {}
        self.timestep_to_errors_aggregated = {}
        self.classes_in_experiment = set()
        self.class_column_names = set()
        self.imagined_conditions = {}

    def get_all_data(self):
        experiment_data = []
        for timestep in self.timestep_to_errors:
            timestep_data = []
            for error in self.timestep_to_errors[timestep]:
                timestep_data += error.get_data(self.game_name)
            experiment_data += timestep_data
        return experiment_data

    def get_next_error(self, timestep, class_name):
        col_name = "class_{}".format(class_name)

        if timestep not in self.timestep_to_errors_aggregated:
            for adjusted_timestep in range(timestep, timestep + 1000):
                if adjusted_timestep in self.timestep_to_errors_aggregated:
                    timestep = adjusted_timestep
                    break

        if timestep not in self.timestep_to_errors_aggregated:
            # print "No timestep found for {}".format(timestep)
            return 0, 0

        col_name = "class_{}".format(class_name)
        # print "Timestep: {} Error: {}".format(timestep, self.timestep_to_errors_aggregated[timestep][col_name])
        return timestep, self.timestep_to_errors_aggregated[timestep][col_name]



    def add_timestep_error(self, error):
        if error.timestep not in self.timestep_to_errors:
            self.timestep_to_errors[error.timestep] = []
        self.timestep_to_errors[error.timestep].append(error)

        # if len(error.class_position_errors.keys()) > 0:
        #     print error.class_position_errors
        self.classes_in_experiment |= set(error.class_position_errors.keys())

    def add_step_in_plan_error(self, error):
        if error.step_in_plan not in self.timestep_to_errors:
            self.timestep_to_errors[error.step_in_plan] = []
        self.timestep_to_errors[error.step_in_plan].append(error)

        self.classes_in_experiment |= set(error.class_position_errors.keys())

    def ingest_imagined_conditions(self, errors):
        for e in errors:
            if e.imagined_conditions is not None and len(e.imagined_conditions) > 0:
                for c in e.imagined_conditions:
                    if c not in self.imagined_conditions:
                        self.imagined_conditions[c] = []
                    self.imagined_conditions[c].append(e.imagined_conditions[c])

    def compute_error_metrics(self):


        # create a log file
        log_name = "{}".format(self.game_name)
        log_file = open('{}/{}.log'.format(self.outpath, log_name), "w")



        for timestep in self.timestep_to_errors:
            if timestep not in self.timestep_to_errors_aggregated:
                self.timestep_to_errors_aggregated[timestep] = {}

            self.timestep_to_errors_aggregated[timestep]["position_error"] = mean_position_error(self.timestep_to_errors[timestep])
            self.timestep_to_errors_aggregated[timestep]["reward_error"] = mean_reward_error(self.timestep_to_errors[timestep])
            self.timestep_to_errors_aggregated[timestep]["object_count_error"] = mean_object_count_error(self.timestep_to_errors[timestep])
            self.timestep_to_errors_aggregated[timestep]["event_count_error"] = mean_event_count_error(self.timestep_to_errors[timestep])
            self.timestep_to_errors_aggregated[timestep]["step_in_plan"] = mean_step_in_plan(self.timestep_to_errors[timestep])
            self.timestep_to_errors_aggregated[timestep]["count"] = len(self.timestep_to_errors[timestep])


            for c in self.classes_in_experiment:
                col_name = "class_{}".format(c)
                self.timestep_to_errors_aggregated[timestep][col_name] = mean_class_error(self.timestep_to_errors[timestep], c)
                if self.timestep_to_errors_aggregated[timestep][col_name] > 10:
                    log_file.write("[{}] Review timestep: {}\n".format(c, timestep))
                col_name = "class_count_{}".format(c)
                self.timestep_to_errors_aggregated[timestep][col_name] = compute_counts(self.timestep_to_errors[timestep], c)




            self.ingest_imagined_conditions(self.timestep_to_errors[timestep])
        log_file.close()

    def get_class_column_names(self):
        return ["class_{}".format(c) for c in self.classes_in_experiment if "-" not in c]
