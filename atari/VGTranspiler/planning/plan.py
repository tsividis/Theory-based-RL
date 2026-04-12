"""
Plan
-----

NOTE:
- The only thing that I won't be able to capture if I dump the pickles is the reward
that we are not keeping track off on the imagined state. We could if we have the
initial reward and then I apply the rewards perceived in the events. I would probably
have to use the initial reward in the plan and then apply the reward events
found in the plan.
- I need to add which was the last step that I actually executed from  the plan.
-

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import cPickle as pickle
import json
import os


# Third party
from absl import flags
from absl import logging

FLAGS = flags.FLAGS


class Plan(object):
    """A plan is a sequence of state and actions (s,a)
    """

    def __init__(self):
        self.steps = []
        self.timestep = -1
        self.last_step_executed = 0
        self.last_timestep_executed = -1

    def get_next_step(self):
        """
        Returns the next action to execute
        """

        if self.last_step_executed < len(self.steps):
            logging.info("[D2] Getting next step")
            logging.info("[D2] Last step executed: {}".format(self.last_step_executed))

            next_step =  self.steps[self.last_step_executed]
            logging.info("[D2] action: {}".format(next_step["action"]))
            self.last_step_executed += 1
            return next_step

        else:
            raise IndexError("No more steps to execute")

    def get_last_step_executed(self):
        """
        Returns the last step executed
        """
        return self.last_step_executed

    def more_actions_in_plan(self):
        """
        Returns true if there are more actions to execute
        """
        return self.last_step_executed < len(self.steps)

    def get_steps(self):
        """
        Returns the steps of the plan
        """
        return self.steps

    def get_length(self):
        """
        Returns the length of the plan
        """
        return len(self.steps)

    def get_json(self):
        """
        Returns the plan in json format
        """
        return {
            "plan_id": self.timestep,
            "steps": self.steps,
            "last_step_executed": self.last_step_executed,
        }

    def empty(self):
        """
        Returns True if the plan is empty
        """
        return len(self.steps) == 0

    def add_step(self, node, subgoal_reached):
        """
        Adds a step to the plan
        """
        logging.info("[D0] Adding step to plan")

        if len(self.steps) == 0:
            self.timestep = node.state["timestep"]

        step = {
            "state": node.state,
            "timestep": node.state["timestep"],
            "step_in_plan": node.level,
            "action": node.action,
            "parent_state": node.parent.state,
            "value": node.val,
            "value_dict": node.val_dict,
            "executed": False,
            "subgoal_reached_in_plan": subgoal_reached,
        }
        self.steps.insert(0, step)

    def dump(self):
        logging.info("[D1] Dumping plan")
        print self

        if not self.empty():
            # Create the directory
            outpath = "experiments/{}/{}/{}/{}/model_mismatch_data_{}/plans/".format(
                FLAGS.env,
                FLAGS.game_name,
                FLAGS.date,
                FLAGS.experiment_id,
                FLAGS.experiment_id,
            )
            if not os.path.exists(outpath):
                os.makedirs(outpath)

            # Dump the plan
            filename = "plan_{}_{}.p".format(self.timestep, FLAGS.experiment_id,)

            with open(outpath + filename, "wb") as f:
                pickle.dump(self.get_json(), f)



    def __repr__(self):
        msg = """
        <Plan>
        length: {},
        timestep: {},
        last_step_executed: {},
        """.format(
            len(self.steps),
            self.timestep,
            self.last_step_executed,
        )
        return msg
