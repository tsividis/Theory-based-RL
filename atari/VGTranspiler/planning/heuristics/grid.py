from IPython import embed

"""
grid
----------
This class helps discretizing space. The purpose is to allow the heuristics to
penalize static behavior in agent and incentivize exploratory behavior.
- Heatmap
- Visitor map

TODO: creation of maps. Interesting class management.
    Alex created a Parent class Map, then create subclasses (visitors map, temp map) that inherited from it.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third party
import numpy as np


# Local
# from planning.color2class import update_state_names, color2classes

PLAYER_CLASS = "6"

#####################
#                   #
#        grid       #
#                   #
#####################


class Grid:
    """
    A class for discretizing space and assigning value to states accorrding to
    position of player in grid. Penalizing places where the player has spent too
    much time.

    Attributes:
        name: name of heuristic in this case "Grid".
        color2classes: object for interpreting color of objects as class names.
        grid_dim: square grid dimension: grid_dim x grid_dim
        sq_dim: square quadrant dimension: grid_dim x grid_dim
        dim: grid dimension (dim x dim)
        grid: define grid as a matrix of zeros.
        quadrant_penalty: penalty for remaining in same quadrant
        q_exp: penalization growth factor

    Public functions:
        __call__: Compute heuristic value for position of player in grid.
        get_quadrant: Get grid quadrant where player is positioned.
        get_quadrant_value: Get quadrant value for player's position.
        update_grid: Update values of grid according to player's position.

    """

    def __init__(self, heuristic_name, heuristic_params):
        """Grid constructor."""
        self.name = heuristic_name
        # self.color2classes = heuristic_params["color2classes"]
        self.grid_dim = 5000
        self.sq_dim = 40
        self.dim = self.grid_dim / self.sq_dim
        self.grid = np.zeros((self.dim, self.dim))
        self.quadrant_penalty = heuristic_params["grid_quadrant_penalty"]
        self.q_exp = 1.005

    def __call__(self, state):
        """Compute heuristic value for position of player in grid.

        Args:
            state: description of game state.

        Return:
            win: True, for subgoal reached. False, otherwise.
            value: quadrant value for player's position.
        """
        val = self.get_quadrant_value(state)
        win = False
        return win, val

    def get_quadrant(self, state):
        """Get agent's position in grid."""
        # TODO: could be ommited and sent as parameter
        # update names of instances (barries, goals, player and bullets(variety))
        # update_state_names(state, self.color2classes)

        for instance in state["instances"].values():

            if instance["name"] == PLAYER_CLASS: # TODO(JP): change to Heuristic Param.
                x = instance["position"][0]
                y = instance["position"][1]
                # print 'Player is in position ({},{})'.format(x,y)

                # compute quadrant
                x_q = int((x + self.grid_dim / 2) / self.sq_dim)
                y_q = int((y + self.grid_dim / 2) / self.sq_dim)
                return x_q, y_q
        return 0, 0

    def get_quadrant_value(self, state):
        """Get quadrant value for player's position."""
        x_q, y_q = self.get_quadrant(state)
        try:
            val = self.grid[y_q][x_q]
        except:
            val = 0.0
        return val

    def update_grid(self, state):
        """Update values of grid according to player's position.

        Args:
            state: description of game state.
        """
        x, y = self.get_quadrant(state)
        self.grid[y][x] += self.quadrant_penalty
