from vgengine.systems.control import Controller as _Controller
from vgengine.systems import control

from experience_replay import experience_replay
from theory import Theory
from mutator import init_params, sample_params, swap_into_theory, param_to_from_array
# from detection_engine import conduct_inference
from detection_inference.rules_theory import Rules_Theory

from random import randint
import numpy as np
from copy import deepcopy
import json
from time import time
import math

from IPython import embed

""" short explanation as of 1/2/19:

The way Controllers work is that their update function gets called every timestep.
This function has access to the full game state via self.parent.scene,
but our agent should only be allowed to access self.parent.scene.get_observable_state(),
or equivalently self.parent.scene.observation_history, which is a list of exactly those observable states.

One possible controller is Keyboard(), which is you inputting keystrokes,
and other is Agent(), which is the beginnings of our Atari-learning AI.
You'll find it VGTranspiler/inference/agent.py,
and right now it takes a pre-set sequence of actions and then does a random move every four frames.
It also has Theories about the game rules,
which can be inspected in inference/theory.py and example usage is in inference/experience_replay.py.

The planner would essentially be the second half of that update function,
with the first half being inference to learn the correct Theory.
"""

"""
Tutorial #goals:

Augment set_attr_nonbreaking for new attributes
"""

class Agent(_Controller):
    def __init__(self, **kwargs):
        super(Agent, self).__init__()
        self.timesteps = 0
        self.action_history = []
        self.npop = 2 # number of perturbations to try on the parameter space to approximate a gradient
        self.theories = {'best': Theory(base_desc_filename='examples/agent_test/agent_test.vgdl')}
        working_theory = self.theories['best'].copy()
        # working_theory.remove_all_rules()
        # working_theory.remove_action_set("Grid")
        pd = init_params(None)
        self.theories['params'] = {}
        self.theories['params']['working_theory'] = pd ## programmer-readable theory. Dictionary with labels
        self.theories['working_theory'] = working_theory

        # for testing. eventually have a planner and stuff obviously
        # Most games currently are triggered by keypress, but that has to be preceded by a different press in order
        # to be detected. So either intersperse, or use a game desciption that expects something else.
        self.actions_to_do = [
                None,
                control.Keyboard.K_SPACE,
                None,
                control.Keyboard.K_SPACE,
            ]

        print "\nFYI: you are having the agent play this game! (see .vgdl file to change this)\n"

    def __str__(self):
        return '<Agent Controller>'

    def update(self, **kwargs):
        ## happens every frame
        ## agent sees the scene through self.parent.scene (and has full access to it)
        ## to ensure kosher state-getting, we're only allowed to use scene.observation_history (Nate added this)
        ##  That's generated in scene.py
        parent = self.parent

        action = None
        if self.timesteps < len(self.actions_to_do):
            action = self.actions_to_do[self.timesteps]
        elif self.timesteps % 4 == 0:
            action = [control.Keyboard.K_RIGHT,control.Keyboard.K_LEFT,control.Keyboard.K_UP,control.Keyboard.K_DOWN][randint(0,3)]
        self.press(action)
        self.action_history.append(action)

        # mass setting example/proof
        '''
        from vgtranspiler.lexicon.components import Body
        for o in parent.scene._game_objects:
            if type(o.body) == Body.Dynamic:
                o.body._set_mass(10)
        '''
        # elasticity setting example/proof
        '''
        from vgengine.systems.physics import Shape
        for o in parent.scene._game_objects:
            for c in o._components:
                if issubclass(type(c), Shape):
                    c._set_elasticity(0.2)
        '''
        # rule adding example
        '''
        if self.timesteps == 2:
            # this is to make sure the theory scene is populated
            sah = zip(parent.scene.observation_history, self.action_history)
            experience_replay(sah, self.theories['working_theory'])
            # now add rules
            t = self.theories['working_theory']
            newrule = {'conditions': [{'name': 'Adjacent', 'params': ['Player', 'Barrier', 50.0], 'sign': 'pos'}], 'effects': [{'name': 'Kill', 'params': ['Barrier']}], 'flag': 1}

            t._game_desc['descriptions']['rules'].append(newrule)

            # generate and format new rule
            parsedrule = t._transpiler._build_rules([newrule])
            parsedrule = {'asdf': v for k,v in parsedrule.items()} # renaming rule to avoid collisions
            parsedrule['asdf'].rule_name = 'asdf'

            t.scene._lexicon.rules.update(parsedrule)
            t.scene._add_rule(parsedrule['asdf'])
        '''
        # rule removing example
        '''
        if self.timesteps == 2:
            rule_to_remove = 0
            # t = self.theories['working_theory']
            # t._game_desc['descriptions']['rules'].pop(rule_to_remove)

            del parent.scene._lexicon.rules['Rule' + str(rule_to_remove)]
            parent.scene.rules.pop(0)
            del parent.scene._event_handlers['Rule' + str(rule_to_remove)]
        '''
        # confirming new theory add/remove rule works (update: confirmed)
        '''
        if self.timesteps == 48:
            newrule = {'conditions': [{'name': 'Adjacent', 'params': ['Player', 'Barrier', 50.0], 'sign': 'pos'}], 'effects': [{'name': 'Kill', 'params': ['Barrier']}], 'flag': 1}
            # this is to make sure the theory scene is populated
            sah = zip(parent.scene.observation_history, self.action_history)
            print np.mean(experience_replay(sah, self.theories['working_theory']))
            t = self.theories['working_theory']
            t.remove_rule_nonbreaking('Rule0')
            print np.mean(experience_replay(sah, self.theories['working_theory']))
            ## once you add multiple rules, come up with a good rule-naming convention.
            t.add_rule_nonbreaking('asdf', newrule)
            print np.mean(experience_replay(sah, self.theories['working_theory']))
        '''
        th = Rules_Theory()

        # testing stuff
        if (self.timesteps + 1) % 50 == 0:
            print "DOING experience_replay to improve param vector on timestep" , self.timesteps
            sah = zip(parent.scene.observation_history, self.action_history)
            state_action_history = sah#[:6] + sah[37:] # hack for now to cut out the boring middle part and speed things up
            # test two game desc on whatever has happened so far

            # calls conduct inference to identify inferred theory
            inferred_theory = conduct_inference(state_action_history)

        self.timesteps += 1

if __name__ == '__main__':
    import argparse
    import pickle

    parser = argparse.ArgumentParser(description="Interpret from existing pkl file.")
    parser.add_argument('sah_pickle', type=str, help='pickled state action history file')
    args = parser.parse_args()

    # load the pickled state action history and directly conduct inference
    state_action_history = pickle.load( open( args.sah_pickle, "rb" ) )
    inferred_theory = conduct_inference(state_action_history)
