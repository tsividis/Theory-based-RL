"""
memory_monitor.py
-----
A class for profiling memory usage.

-----
TODO(JP): Keep track of the size of objects in the experiment.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import cPickle as pickle
import time
import os
import sys

# Third party
from absl import app
from absl import flags
from absl import logging
import resource

FLAGS = flags.FLAGS


#####################
#                   #
#   Memory Monitor  #
#                   #
#####################

class MemoryMonitor(object):
    """A class for profiling memory usage."""

    def __init__(self):
        self.timestep_to_gb = {}
        self.time_to_gb = {}
        self.time_to_msg = {}

    def record(self, timestep):
        """record memory usage"""
        self.timestep_to_gb[timestep] = self._get_memory_usage()

    def sample(self, msg=""):
        """Sample memory usage."""
        milliseconds = time.time() * 1000
        self.time_to_gb[milliseconds] = self._get_memory_usage()
        self.time_to_msg[milliseconds] = msg

    def log(self):
        """Log memory use."""
        logging.info("[Memory] {} GB".format(self._get_memory_usage()))

    def dump(self):
        """Dump a pickle with dict timestep_to_gb in experiment dir: memory.p."""
        filename = "experiments/{}/{}/{}/{}/memory.p".format(
            FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
        )
        with open(filename, "wb") as fp:
            pickle.dump(self.timestep_to_gb, fp)

    def _get_memory_usage(self):
        """Get memory usage in GB."""
        memory_usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gb_units = 1e9 if sys.platform == "darwin" else 1e6
        return memory_usage / gb_units
