from vgengine.systems.control import Controller as _Controller
from vgengine.systems import control

# from experience_replay import experience_replay
from vgtranspiler.lexicon.vgdl.vgdl_property import Color
from theory import Theory

from random import randint
from copy import deepcopy

import json, sys

# from IPython import embed

""" short explination as of 1/7/19:

Starting with basic controllers and will move to more complex ones from there.

This one plays dodge, using the ideal theory provided.
Using a sort of DFS/A* to search for a path to a score increase.

"""

# Borrowing Nate's code to get back to class name-space from color-space
def float2rgb(tup):
    return (int(round(tup[0]*255)),int(round(tup[1]*255)),int(round(tup[2]*255)))
def update_state_names(state, color2class):
    for i_state in state['instances'].values():
        i_state['name'] = color2class[float2rgb(i_state['color'])]
def color2classes(h_classes, color2class={}):
    for vgdl_class in h_classes:
        if 'color' not in vgdl_class['props']:
            color2classes(vgdl_class['children'], color2class)
        else:
            color = vgdl_class['props']['color']
            name = vgdl_class['name']
            if color in Color:
                color = Color[color]
            color2class[color] = name
    return color2class


"""
Agent which calls simulate and such
"""
class BasicAgent(_Controller):
    def __init__(self, **kwargs):

        super(BasicAgent, self).__init__()

        self.AVAILABLE_ACTIONS = [control.Keyboard.K_RIGHT,control.Keyboard.K_LEFT,control.Keyboard.K_UP,control.Keyboard.K_DOWN]

        self.action_history = []
        self.theories = {'best': Theory(base_desc_filename='examples/dodge_physics/dodge_physics.vgdl')}

        # For converting color-space into object-space
        self.color2classes = color2classes(self.theories['best'].game_desc['descriptions']['classes'])

        # Find reward/win condition. Assume only one.
        self.win_condition = None
        for rule in self.theories['best'].game_desc['descriptions']['rules']:
            for effect in rule['effects']:
                if effect['name'] == 'IncrementAttribute' and effect['params'][1] == 'score':
                    # This sort of assumes adjacency condition.
                    self.win_condition = (rule['conditions'][0]['params'][0], rule['conditions'][0]['params'][1])
                    break
            if self.win_condition is not None:
                break

        self.counter = 0
        self.ACTION_LIMIT = 10 # press once per 30 frames

        print self.win_condition

        print '\ntest line here'
        print "FYI: you are having the agent play this game! (see .vgdl file to change this)\n"

    #def __str__(self):
    #   return '<BasicAgent Controller>'

    def update(self, **kwargs):

        # return quick if beneath action_limit
        self.counter += 1
        if self.counter % self.ACTION_LIMIT != 1:
            self.press()
            return

        parent = self.parent

        print '---------------------\nrunning update'

        action, done = self.choose_action(parent.scene.get_observable_state(), self.theories['best'])
        if done:
            if action < len(self.AVAILABLE_ACTIONS):
                print 'chose action '+['R','L','U','D'][action]
                self.press(self.AVAILABLE_ACTIONS[action])
            else:
                print 'chose no action'
                self.press()
        else:
            print "Couldn't find an action set not leading to a kill condition. Moving randomly."
            self.press(self.AVAILABLE_ACTIONS[randint(0,3)])

        self.action_history.append(action)

    def reward_model(self, state):
        print 'reward model'
        # Identify player and goal
        player, goal = None, None
        for instance in state['instances'].values():
            if instance['name'] == self.win_condition[0]:
                player = instance
            elif instance['name'] == self.win_condition[1]:
                goal = instance
        if player is None or goal is None:
            print "uh-oh, something went wrong. Couldn't find goal/player"
        return 1 / (1+((player['position'][0]-goal['position'][0])**2+(player['position'][1]-goal['position'][1])**2))

    def choose_action(self, state, theory, depth=0, MAX_DEPTH=0):

        print 'Entered choose_action at depth', depth

        if depth > MAX_DEPTH: return None, True

        update_state_names(state, self.color2classes)

        print 'Updated state names'

        def gen_next_states(state):
            next_states = []
            for a in range(len(self.AVAILABLE_ACTIONS)+1): # Also possibility of doing nothing
                # now set up the next frame
                ##### print '\n\n\n\n\n', json.dumps(state, sort_keys=True, indent=4)
                sys.stderr.write('gonna set theory scene state\n')
                theory.scene.set_state(state, create_mode=True)
                print 'set theory scene state from', id(self)
                
                # simulate action being taken
                if a < len(self.AVAILABLE_ACTIONS):
                    theory.scene.step(action=self.AVAILABLE_ACTIONS[a])
                else:
                    theory.scene.step()
                # Simulate what will happen while we can't take actions
                for i in range(1, self.ACTION_LIMIT):
                    if not theory.scene.running: break
                    theory.scene.step()
                if a < len(self.AVAILABLE_ACTIONS):
                    print 'simulated action '+['R','L','U','D'][a]
                else:
                    print 'simulated no action'

                # Test if state was terminal
                if theory.scene.running or theory.scene.won:

                    # get state from theory
                    new_state = theory.scene.get_state()
                    print 'made new_state'

                    next_states.append(new_state)
                    if theory.scene.running:
                        print "New state isn't terminal -- appending"
                        next_states[-1]['val'] = self.reward_model(new_state) # How far off we are
                    elif theory.scene.won:
                        print "New state is winning -- appending"
                        next_states[-1]['val'] = 999 # This is good
                    next_states[-1]['action'] = a # Action that got us here
                    # print active_state
                    print 'val', next_states[-1]['val']
                print 
            return next_states

        print 'going to generate next states'
        try_states = gen_next_states(state)
        print 'finsihed generating next states'
        try_states = sorted(try_states, key=lambda t: t['val']) # best at back
        print [(['R','L','U','D','None'][t['action']], t['val']) for t in try_states]

        while len(try_states) > 0:
            try_state = try_states.pop()
            # go deeper!
            print 'Recursing another level: level=%d'%(depth+1)
            _, done = self.choose_action(try_state, theory, depth+1, MAX_DEPTH)
            if done: return try_state['action'], True
        print 'Backing up a level'
        return None, False