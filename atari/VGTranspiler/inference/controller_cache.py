"""
controller_cache.py
---

This classes will handle evaluation of controllers.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third party
import numpy as np


#####################
#                   #
#   Cache Objects   #
#                   #
#####################

class Cache(object):
    """
    Cache object to store per-object error for Controller parametrization for
    different classes.
    """

    def __init__(self):
        self.class_to_cache = {}

    def get_error_from_window(self, class_name, controller_id, window_size):
        if class_name not in self.class_to_cache.keys():
            return None

        error = self.class_to_cache[class_name].get_error_from_window(
            controller_id, window_size
        )
        return error

    def get_error(self, class_name, controller_id, timestep):
        if class_name not in self.class_to_cache.keys():
            return None

        error = self.class_to_cache[class_name].get_error(controller_id, timestep)
        return error

    def get_last_evaluated_timestep_from_class(self, class_name):
        if class_name in self.class_to_cache.keys():
            return self.class_to_cache[class_name].get_last_evaluated_timestep()
        return 0

    def save_errors(self, class_name, controller_id, errors):
        # instantiate new controller cache if it doesn't exist
        if class_name not in self.class_to_cache.keys():
            self.add_class(class_name)

        self.class_to_cache[class_name].save_errors(controller_id, errors)

    def add_class(self, class_name):
        self.class_to_cache[class_name] = ClassCache(class_name)

    def __repr__(self):
        msg = """
        <Cache>
        Number of classes: {}
        """.format(
            len(self.class_to_cache.keys()),
        )
        return msg


class ClassCache(object):
    """Cache object for per-object error for a parametrization for a particular class.
    """

    def __init__(self, class_name):
        self.class_name = class_name
        self.controllers_to_cache = {}

    def get_error(self, controller_id, timestep):
        if controller_id not in self.controllers_to_cache.keys():
            return None
        return self.controllers_to_cache[controller_id].get_error(timestep)

    def get_error_from_window(self, controller_id, window_size):
        return self.controllers_to_cache[controller_id].get_error_from_window(
            window_size
        )

    def get_last_evaluated_timestep(self):
        """
        Get the last evaluated timestep the current class.
        :return: The last timestep that has been cached.
        """
        timesteps = [0]
        for controller_id in self.controllers_to_cache.keys():
            last_evaluated_timestep = self.controllers_to_cache[
                controller_id
            ].get_last_evaluated_timestep()
            timesteps.append(last_evaluated_timestep)

        return max(timesteps)

    def save_errors(self, controller_id, errors):
        # instantiate new controller cache if it doesn't exist
        if controller_id not in self.controllers_to_cache.keys():
            self.add_controller(controller_id)

        # Save errors for controller parametrization
        self.controllers_to_cache[controller_id].save_errors(errors)

    def add_controller(self, controller_id):
        self.controllers_to_cache[controller_id] = ControllerCache(controller_id)

    def __repr__(self):
        msg = """
        <ClassCache>
        Class Name: {},
        Number of hypothesis: {}
        """.format(
            self.class_name,
            len(self.controllers_to_cache.keys()),
        )
        return msg


class ControllerCache(object):
    """
    This abstraction should contain the information from the evaluation of
    this particular controller hypothesis. The error is per-object error.
    """

    def __init__(self, controller_id):
        self.controller_id = controller_id
        self.timestep_to_error = {}  # per-object error in step
        self.last_evaluated_timestep = 0

    def get_error(self, timestep):
        if timestep in self.timestep_to_error.keys():
            return self.timestep_to_error[timestep]
        elif timestep <= self.last_evaluated_timestep:
            return 1e-7
        else:
            return None

    def is_evidence_new(self):
        size_of_cache = len(self.timestep_to_error.keys())
        return size_of_cache - self.last_query_size_of_cache >= 50

    def get_error_from_window(self, window_size):
        """
        Got to do it the other way around. Look for the timestes in the cache.
        """
        errors = []
        num_steps_considered = 0
        for timestep in range(self.last_evaluated_timestep, 0, -1):
            if timestep in self.timestep_to_error.keys():
                errors.append(self.timestep_to_error[timestep])
                num_steps_considered += 1
            if num_steps_considered >= window_size:
                break

        self.last_query_size_of_cache = len(self.timestep_to_error.keys())
        return np.mean(errors)

    def save_errors(self, timestep_to_error):
        # logging.info("Saving errors for controller {}".format(self.controller_id))
        # logging.info("Timestep to error: {}".format(timestep_to_error))
        for timestep, per_object_error in timestep_to_error.iteritems():
            self.timestep_to_error[timestep] = per_object_error

        if len(self.timestep_to_error) > 0:
            self.last_evaluated_timestep = max(self.timestep_to_error.keys())

    def get_last_evaluated_timestep(self):
        return self.last_evaluated_timestep

    def __repr__(self):
        msg = """
        <ControllerParametrization>
        Controller_id:{}
        mean error: {}
        Number_of_timesteps: {}
        Last timestep: {}
        """.format(
            self.controller_id,
            np.mean(self.timestep_to_error.values()),
            len(self.timestep_to_error),
            self.last_evaluated_timestep,
        )
        return msg