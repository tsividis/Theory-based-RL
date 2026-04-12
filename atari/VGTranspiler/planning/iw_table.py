"""
iw_table.py
------------------------------------
A class that implements Iterated-Width for novelty evaluation and prunning of
non-novel enough states in planning phase.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from itertools import combinations
import time

# Third party
from absl import logging
import numpy as np

# Local
from helpers import Helpers as _Helpers

HELPERS = _Helpers()

#####################
#                   #
#      IW_table     #
#                   #
#####################


class IW_table(object):
    """
    A class that implements iterative width novelty state check.

    Attributes:
        stage: number of atoms in observations of the world.
        table: observations of the world.
        _objects: manages novelty in terms of presence.
        pruned: list of non-novel states that should be explored when changing state.
        novel: list of novel states in found during search.

    Functions:
        add: add state to iw table.
        is_novel: check novelty of state
        _generate_observations
    """

    def __init__(self):
        self.stage = 1
        self.table = set()
        self._objects = set()
        self.pruned = []
        self.novel = []

    def add(self, state, in_next_stage=False):
        """Add atoms (observations in state)to iw table for current stage (n).

        Args:
            state: description of game state.
            in_next_stage: true if this function os being called in next_stage function.
        """
        obervations_iterator = self._generate_observations(state)
        for obs in obervations_iterator:
            self.table.add(obs)

        if not in_next_stage:
            self.novel.append(state)

    def is_novel(self, node):
        """Return true if state is novel. False otherwise."""
        obervations_iterator = self._generate_observations(node.state)

        for index, obs in enumerate(obervations_iterator):
            if obs not in self.table:
                return True

        self.pruned.append((node.val, node))
        return False

    def _generate_observations(self, state):
        """Generate iterator with observations for state.

        Args:
            state: description of game state.

        Returns:
            An iterator with the observations that correspond to current IW stage.
        """
        observations = set()
        no_tracking = HELPERS.get_no_tracking_list(state)

        # object-state observations
        for k, instance in state["instances"].iteritems():
            if instance["name"] in no_tracking:
                continue
            object_observation = HELPERS.ObjectState(
                instance["name"],
                instance["position"][0],
                instance["position"][1],
                instance["orientation"],
            )
            observations.add(object_observation)
            self._objects.add(k)

        # presence observations
        for obj in self._objects:
            presence = obj in state["instances"].keys()
            presence_observation = HELPERS.ObjectPresence(obj, presence)
            observations.add(presence_observation)

        return combinations(observations, self.stage)

    def next_stage(self):
        """Manage iteration to next IW stage.

        Manage adding n-stage observations of explored states to iw table and increase
        local stage.
        """
        logging.info("/" * 25)
        logging.info("New IW stage ({})".format(self.stage + 1))
        logging.info("/" * 25)

        self.stage += 1
        for state in self.novel:
            self.add(state, in_next_stage=True)
        self.pruned = []
        self.novel = []

    def reset(self):
        """Reset attributes in object."""
        self.stage = 1
        self.table = set()
        self.pruned = []
        self.novel = []
        self._objects = set()
