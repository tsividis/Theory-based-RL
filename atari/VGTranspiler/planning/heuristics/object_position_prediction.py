"""
object_position_prediction.py
----------
Make agent disappear in current game and simulate N steps forward until a condition
is met.

NOTE: NOT FUNCTIONAL

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################


##############################
#                            #
# object_position_prediction #
#                            #
##############################


class ObjectPositionPrediction:
    """
    A class that computes value for a node according to a object position prediction
    strategy.

    Public functions:
        __call__: Compute heuristic value for object position prediction.
        future_prediction: Predict N steps forward for all objects.
    """

    def __init__(self):
        raise NotImplementedError

    def __call__(self, state):
        """Compute heuristic value for object position prediction."""
        return 0

    def future_prediction(self, state, N, objects_to_omit=[]):
        """Predict N steps forward for all objects.

        FIXME: This function is out of date,

        Args:
            state: description of game state.
            scene: game simulator.
            N: number of steps to smulate.
            objects_to_omit: list of objects (IDs) won't be considered in simulation.

        Returns:
            future: list of the predicted states. Return future states for the next N
            timesteps, omitting the presence of all objects in objects_to_omit.
            NOTE: Does not include current state.
        """

        # Remove objects that are not relevant
        for obj in objects_to_omit:
            state["instances"].pop(obj, None)

        future = []

        for i in xrange(N):
            state = self.simulate(
                self.theories["best"], copy.deepcopy(state), None
            )  # FIXME: simulation is now called from scene.
            future.append(copy.deepcopy(state))

        return future
