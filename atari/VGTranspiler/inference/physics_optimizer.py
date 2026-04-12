from absl import app
from absl import flags
from absl import logging

from load_theory import update_state_names, color2classes
from theory import Theory
from vgtranspiler.engine.vgdl_object import VGDLObject
from vgtranspiler.lexicon.vgdl.vgdl_property import BodyType
from inference.experience_replay import experience_replay

import pickle
import tqdm
import copy
import numpy as np
import time

FLAGS = flags.FLAGS

if __name__ == "__main__":
    flags.DEFINE_string("replay", None, "Path to replay file.", short_name="r")
    flags.DEFINE_string("base_theory", None, "Path vgdl description.")

PARAMS = ["mass"]


class Optimizer(object):
    def __init__(self, base_theory, params, state_action_history, class_names):
        self.base_theory = base_theory
        self.params = params
        self.state_action_history = state_action_history
        self.class_names = class_names # get_optimizable_class_names(base_theory)

        self.best_params = self.empty_param_dict()

    def empty_param_dict(self):
        return {
            class_name: {param: None for param in self.params}
            for class_name in self.class_names
        }

    @staticmethod
    def iterate_params(guess):
        for class_name, params in guess.items():
            for param, val in params.items():
                yield class_name, param, val

    def get_space(self, param):
        return self.base_theory.scene._lexicon.properties[param].space

    def optimize(self, params):
        pass


class RandomOptimizer(Optimizer):
    def __init__(self, base_theory, params, state_action_history, trials=100):
        super(RandomOptimizer, self).__init__(base_theory, params, state_action_history)

        self.trials = 100
        self.current_theory = self.base_theory
        self.best_theory = self.current_theory
        self.best_error = float("inf")

    def optimize(self):
        pbar = tqdm.tqdm(range(self.trials))
        for trial in pbar:

            self.current_params = self.empty_param_dict()

            for param in self.params:
                for class_name in self.class_names:
                    val = self.get_space(param).sample()
                    self.current_params[class_name][param] = val

                    set_param(self.base_theory, class_name, param, val)

            errors = experience_replay(self.state_action_history, self.current_theory)

            if sum(errors) < self.best_error:
                self.best_params = self.current_params
                self.best_error = sum(errors)

                print_optimized_params(self.best_params)

            pbar.set_description("Best error: %.2f" % (self.best_error))


class AnalyticalGradientOptimizer(Optimizer):
    def __init__(
        self, base_theory, params, state_action_history, class_names, dt=0.01, lr=0.1, steps=10
    ):
        super(AnalyticalGradientOptimizer, self).__init__(
            base_theory, params, state_action_history, class_names
        )

        self.steps = steps
        self.dt = dt
        self.lr = lr

        # Start with a random parameter guess.
        self.guess = self.empty_param_dict()
        for class_name, param, val in Optimizer.iterate_params(self.guess):
            self.guess[class_name][param] = self.get_space(param).sample()

        # get initial error
        error = self.get_error_for(self.guess)
        logging.info("Step: %i, Error %.2f" % (0, error))
        print_optimized_params(self.guess)


    def get_error_for(self, guess):
        for class_name, param, val in Optimizer.iterate_params(guess):
            set_param(self.base_theory, class_name, param, val)

        # reset theory after setting properties
        # reset_theory(self.base_theory, self.state_action_history)

        errors = experience_replay(
            self.state_action_history,
            self.base_theory,
            window_size=5,
            continuous_motion=True,
            instance_name=self.class_names[0]
        )

        return sum(errors)

    def get_partial_gradient(self, class_name, param):
        """Compute how the class_name-param pair affects the output of the objective.
        """

        self.differential = copy.deepcopy(self.guess)
        self.differential[class_name][param] += self.dt
        self.differential[class_name][param] = self.get_space(param).clip(
            self.differential[class_name][param]
        )

        error_before = self.get_error_for(self.guess)
        error_after = self.get_error_for(self.differential)

        return (error_after - error_before) / self.dt

    def optimize(self):
        start = time.time()
        for step in range(self.steps):
            # Compute partial gradients.
            self.gradients = self.empty_param_dict()

            for class_name, param, _ in Optimizer.iterate_params(self.guess):
                self.gradients[class_name][param] = self.get_partial_gradient(
                    class_name, param
                )

            # decide learning rate
            if step >= 25:
                self.lr = 0.01

            # Apply gradients to guess!
            for class_name, param, _ in Optimizer.iterate_params(self.guess):
                self.guess[class_name][param] += (
                    -self.gradients[class_name][param] * self.lr
                )

                # If we ever get out of bounds, this will clip it into place.
                self.guess[class_name][param] = self.get_space(param).clip(
                    self.guess[class_name][param]
                )

            if len(self.guess) == 0:
                raise ZeroDivisionError("No property changed during the first physics optimizer step")
            logging.debug("Step: %i, Error %.2f, per-object error: %.2f" % (step + 1, self.get_error_for(self.guess),self.get_error_for(self.guess)/(len(self.guess) * len(self.state_action_history))))
            print_optimized_params(self.guess, gradients=self.gradients)

        logging.debug('TIME TAKEN FOR PHYSICS OPTIMIZER: {}'.format(time.time() - start))

        return self.guess


def set_param(theory, class_name, param, value):
    game_objects = [s for s in theory.scene._game_objects if s.name == class_name]

    for game_object in game_objects:
        if param == "elasticity":
            game_object.elasticity = value

        if param == "mass":
            if game_object.body_type == BodyType["DYNAMIC"]:
                game_object.mass = value


    # NOTE (Ajay): old code for when we were first setting properties to theory and then resetting scene
    # for _class in theory.game_desc['descriptions']['classes']:
    #    if _class['name'] == class_name:
    #        if param == "elasticity":
    #            _class['props']['elasticity'] = value
    #        if param == "mass":
    #             if _class['props']['body']['name'] == 'Dynamic':
    #                 _class['props']['mass'] = value


def reset_theory(theory, state_action_history):
    """If we modified a theory with some new controllers, we want to reinitialize
    the scene.
    """
    theory._scene = None
    state, _ = state_action_history[0]
    theory.scene.set_state(state, planner_state=False, create_mode=True)
    # NOTE(JP): WEIRD why does this solve the inconsistency. Why do we need to take a
    # first step so that everything works.
    theory.scene.step(action=None)
    theory.scene.step(action=None)


def get_optimizable_class_names(theory):
    """The optimizable class names are the children level class names that we can
    actually fiddle with.
    """

    return set([s.name for s in theory.scene._game_objects])


def get_leaf_class_names(theory):
    def dfs(nodes):
        leaves = []

        for node in nodes:
            if "children" in node and len(node["children"]):
                leaves.extend(dfs(node["children"]))
            else:
                leaves.append(node["name"])

        return leaves

    return dfs(theory.game_desc["descriptions"]["classes"])


def print_optimized_params(best_params, gradients=None):
    for class_name, params in best_params.items():
        logging.info(class_name)

        for param, val in params.items():
            if gradients and gradients[class_name][param] != 0:
                logging.info("\t%s: %.2f (%+.2f)" % (param, val, gradients[class_name][param]))
            else:
                logging.info("\t%s: %.2f" % (param, val))


def strip_params(params, theory):
    """Garble up params from a theory, so we have to guess it, instead of being given
    the correct params for the theory.
    """

    class_names = get_optimizable_class_names(theory)

    for param in params:
        space = theory.scene._lexicon.properties[param].space
        for class_name in class_names:

            set_param(theory, class_name, param, 0.1)

    return theory



def main(argv):
    # Load state action history.
    with open(FLAGS.replay, "rb") as f:
        state_action_history = pickle.load(f)

    # Load base theory, this is the correct theory.
    base_theory = Theory(base_desc_filename=FLAGS.base_theory)

    # Update theory with instances from the state action history.
    color2class = color2classes(base_theory.game_desc["descriptions"]["classes"])
    state, _ = state_action_history[0]
    update_state_names(state, color2class)
    base_theory.scene.set_state(state, planner_state=False, create_mode=True)

    # Hide true paramaters from the optimizer.
    strip_params(PARAMS, base_theory)

    # Optimize!
    # optimizer = RandomOptimizer(base_theory, PARAMS, state_action_history)
    # optimizer.optimize()

    optimizer = AnalyticalGradientOptimizer(base_theory, PARAMS, state_action_history)
    optimizer.optimize()


if __name__ == "__main__":
    app.run(main)
