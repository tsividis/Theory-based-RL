"""
helpers.py
----------
A set of functions that are shared among different kinds of heuristics.

How to use:

(1) Import in file and create object.
>>> from helpers import Helpers as _Helpers
>>> HELPERS = _Helpers()

(2) Call functions:
>>> HELPERS.funciton_name()

----------
TODO: Functions need documentation.
TODO: Some of this function can return to the original file keep only those that are
    used in more than one file

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict
from collections import namedtuple, deque
import json
from math import sqrt
import numpy as np
import random

# Third party
from absl import logging
from absl import flags
FLAGS = flags.FLAGS
from IPython import embed

# Local
from vgengine.systems import control

#####################
#                   #
#      helpers      #
#                   #
#####################

# from helpers import Helpers as _Helpers
# HELPERS = _Helpers()

class Helpers:

    #####################
    #                   #
    #     constants     #
    #                   #
    #####################



    CONDITION_TYPES = {
        'Adjacent': 'ADJACENT',
        'Collision': 'COLLISION',
        'GridAdjacent': 'ADJACENT',
        'GridOverlap': 'ADJACENT',
    }

    INTERACTION_TYPES = {
        'Contact': ['PhysicsCollision', 'Collision', 'Adjacent', 'GridAdjacent', 'GridOverlap'],
        'Destruction': ['Kill']
    }

    # Not really useful
    CONDITION_CONSTANTS = {
        'ADJACENT': -1,
        'COLLISION': -1,
    }

    ACTION_ORDER = {
            275:1,
            273:3,
            274:4,
            276:2,
            32:5,
            None:6
        }

    NOISE_PARAMS = {
        'object_location': (10,10), # std for location offset
        'object_disappearance_probability':.001
    }

    # NAMED TUPLES AND THAT BUSINESS SHOULD BE IN ANOTHER FILE...

    # TODO: Defining default object... does it need to go outside the Agent class
    # def. Object-state (instances: barriers, goal, enemies and player)
    # a collection of type, x, and y (and possibly orientation) for use in IW
    ObjectState = namedtuple("ObjectState",  ["type", "x", "y", "orientation"],)
    ObjectState.__new__.__defaults__ = (None,) * len(ObjectState._fields)

    # a collection of presence for each object for use in IW
    ObjectPresence = namedtuple("ObjectPresence", ["id", "presence"],)
    ObjectPresence.__new__.__defaults__ = (None,) * len(ObjectPresence._fields)

    # custom tuple for managing Spatiotemporal position of interest.
    SpatiotemporalPosition = namedtuple("SpatiotemporalPosition", ["position", "timestep"],)
    SpatiotemporalPosition.__new__.__defaults__ = (None,) * len(SpatiotemporalPosition._fields)

    def does_interaction_of_interest_happen_to_classes_in_state(self, state, interaction_type, class1, class2=None):

        multiple_timestep_events = state['ground_truth_conditions'].values(
        ) + state['ground_truth_effects'].values()
        for timestep_events in multiple_timestep_events:
            for event in timestep_events:
                if self.does_interaction_of_interest_happen_to_classes_in_rule(event, interaction_type, class1, class2):
                    return True

        return False


    def does_interaction_of_interest_happen_to_classes_in_rule(self, rule_clause, interaction_type, class1, class2=None):
        rule_predicate = rule_clause[0]
        return rule_predicate in self.INTERACTION_TYPES[interaction_type] and self.class_pair_in_rule_clause(rule_clause, class1, class2)


    def class_pair_in_rule_clause(self, rule_clause, class1, class2=None):
        rule_class_pair = rule_clause[1]

        if class2 is None:
            if class1 in rule_class_pair:
                return True
        else:
            if (class1, class2) == rule_class_pair or (class2, class1) == rule_class_pair:
                return True
        return False


    def class_pair_in_rule_clauses(self, rule_clauses, class1, class2=None):
        return any([self.class_pair_in_rule_clause(rule_clause, class1, class2) for rule_clause in rule_clauses])


    def generate_rule_representation(self, condition, effect, effect_type):
        '''
        Generate rule representation.
            Rule properties: (effect, condition, condition_params, effect_params)

        Arguments:
            condition: A dict that describes a rule's activation condition.
            effects: List of efects that a condition has on the game.
            effect_type: Type of effect a rule has on reward. (i.e. KILL, LOSE, SCORE, WIN)

        Returns:
            Rule, represented by a dictionary.
        -------------------------------------
        Description of rule.

        Structure - RULE: CONDITION > EFFECTS

        i.e.
        >>> Adjacent(Player, Goal,38) > IncrementAttribute(Player, score, 1), WinGame(), QuitGame()

        Decomposition
        CONDITION
        >>> Adjacent(Player, Goal,38)
        EFFECTS
        >>> (1) IncrementAttribute(Player, score, 1)
        >>> (2) WinGame()
        >>> (3) QuitGame()

        rule representation = {
                'effect': 'WIN',
                'condition': 'ADJACENT',
                'condition_params': ['Player', 'Goal'],
                'effect_params': []
        }
        '''

        # set condition type
        condition_type = self.CONDITION_TYPES[condition['name']]
        # for adjacency
        condition_params = [condition['params'][0], condition['params'][1]]
        # set effect if rule specifies kill
        effect_params = [effect['params'][0]] if effect_type == 'KILL' else []
        # return rule representation
        ## TODO: turn this into a class so that we have a bit more flexibility
        ## Item order in rule_representation __repr__ should mirror order in game rules: (condition, condition_params, effect, effect_params)
        rule_representation = {'effect': effect_type,
                'condition': condition_type,
                'condition_params': condition_params,
                'effect_params': effect_params }
        return rule_representation


    def generate_heuristic_map(self, theory):
        '''
        Simplify the whole theory down to what is relevant for building these
        relationships, which I'm calling the heuristic map.

        Arguments:
            theory: VGEngine object that represents ongoing game.

        Returns:
            Heuristic map, list of rule representations.

        TODO: This is more hacked than it should be -- expand.
        '''

        heuristic_map = []

        # iterate over defined rules
        for rule in theory.game_desc['descriptions']['rules']:
            #print '-'*25 + 'NEW RULE' + '-'*25
            #print json.dumps(rule, indent=4, sort_keys=True)

            # take first element of condition
            condition = rule['conditions'][0]

            # verify condition type is valid (in defined condition types)
            if condition['name'] in self.CONDITION_TYPES:

                # iterate over effects of rules
                for effect in rule['effects']:

                    ## WINNING
                    if effect['name'] == 'WinGame':
                        heuristic_map.append(self.generate_rule_representation(condition, effect, 'WIN'))

                    ## SCORE
                    if effect['name'] == 'IncrementAttribute' and effect['params'][1] == 'score':
                        heuristic_map.append(self.generate_rule_representation(condition, effect, 'SCORE'))

                    # LOSING, DEATH
                    if effect['name'] == 'Kill':
                        # LOSE when instances involved are player and barrier
                        if effect['params'][0] == 'Player' and condition['params'][1] == 'Barrier':
                            heuristic_map.append(self.generate_rule_representation(condition, effect, 'LOSE'))
                        else:
                            heuristic_map.append(self.generate_rule_representation(condition, effect, 'KILL'))

        return heuristic_map


    def get_instances_in_state(self, state, name):
        return {k: v for k, v in state['instances'].items() if v['name'] == name}


    def count_instances_in_state(self, state, name):
        return len(self.get_instances_in_state(state, name))


    def get_instance_position(self, state, name):
        """Get position of first found instance of class name."""
        for id, instance in state['instances'].iteritems():
            if instance['name']==name:
                return instance['position']
        return None


    def distance(self, i1, i2):
        """Return Euclidean distance between two game objects i1, i2"""
        return sqrt((i1['position'][0]-i2['position'][0])**2 + \
                    (i1['position'][1]-i2['position'][1])**2)


    def distance_between_positions(self, a, b):
        """Get distance bewteen two positions."""
        distance = pow((a[0]-b[0])**2 + (a[1]-b[1])**2, .5)
        return distance + 1

    def add_noise_to_state(self, state):
        instances = state['instances']
        k = instances.keys()[0]
        for k, instance in instances.items():
            if random.random() < self.NOISE_PARAMS['object_disappearance_probability']:
                instances.pop(k)
            else:
                offset = np.random.normal((0,0), self.NOISE_PARAMS['object_location'])
                instance['position'] = tuple(instance['position'] + offset)
                instance['bounding_rect'] = (
                    tuple(
                    instance['bounding_rect'][0] + offset),
                    tuple(
                    instance['bounding_rect'][1] + offset)
                    )
        return

    def get_no_tracking_list(self, state):
        """Determine which object classes not to track.
        Args:
            state: description of game state.
        Returns:
        ----------

        TODO: change function name to -> _no_tracking
        """
        count = defaultdict(lambda: 0)
        for key, instance in state['instances'].iteritems():
            count[instance['name']] += 1
        no_tracking = [c for c, v in count.iteritems() if v > 20]
        return no_tracking


    def get_object_of_interest(self, state, name='Ball'):
        """Get object of interest key and dictionary with state description."""
        objects_of_interest = self.get_instances_in_state(state, name)

        if objects_of_interest:
            k = objects_of_interest.keys()[0]
            return k, objects_of_interest[k]

        return None, None


    """state.py"""

    def diff(self, so1, so2):
        if not isinstance(so2, StateObject) and not isinstance(so2, dict):
            return so1
        diff_dict = {k : so1[k] for k in set(so1) - set(so2)}
        for k in set(so2).intersection(set(so1)):
            if so1[k] != so2[k]:
                diff_dict[k] = diff(so1[k], so2[k])
        return diff_dict

    """
    node.py
    iw_agent.py
    """

    def toKey(self, num):
        """Helper function that returns which arrow was pressed given the action number"""
        if num == control.Keyboard.K_RIGHT:
            return "R"
        elif num == control.Keyboard.K_LEFT:
            return "L"
        elif num == control.Keyboard.K_UP:
            return "U"
        elif num == control.Keyboard.K_DOWN:
            return "D"
        elif num == control.Keyboard.K_SPACE:
            return "SPACE"

    """IW_AGENT.py"""

    def print_state_check(self,instance_id, game_current_state, plan_expected_state, game_next_state):
        """Helper function for printing inconsistency check."""
        name = game_current_state['instances'][instance_id]['name']
        game_position = game_current_state['instances'][instance_id]['position']
        game_velocity = game_current_state['instances'][instance_id]['velocity']
        game_orientation = game_current_state['instances'][instance_id]['orientation']
        game_last_pressed = game_current_state['instances'][instance_id]['last_pressed']

        if instance_id in plan_expected_state['instances']:
            plan_existence = True
            plan_position = plan_expected_state['instances'][instance_id]['position']
            plan_velocity = plan_expected_state['instances'][instance_id]['velocity']
            plan_orientation = plan_expected_state['instances'][instance_id]['orientation']
            plan_last_pressed = plan_expected_state['instances'][instance_id]['last_pressed']
        else:
            plan_existence = False

        if instance_id in game_next_state['instances']:
            game_next_existence = True
            game_next_position = game_next_state['instances'][instance_id]['position']
            game_next_velocity = game_next_state['instances'][instance_id]['velocity']
            game_next_orientation = game_next_state['instances'][instance_id]['orientation']
            game_next_last_pressed = game_next_state['instances'][instance_id]['last_pressed']
        else:
            game_next_existence = False

        logging.info(
        """
        INCONSISTENT: {}
        Game Current: position {}, velocity: {}, orientation: {}, last_pressed {}, timestep: {}
        ~~~~~~~~~~~~~~~~~~~~~~~~~~
        """.format(name, game_position, game_velocity, game_orientation, game_last_pressed, game_current_state["timestep"]))

        # print"""INCONSISTENT: {} \n""".format(name)
        # print "Game Current:\n"
        # for key, value in game_current_state['instances'][instance_id].iteritems():
        #     print key, ' : ', value

        if plan_existence:
            print "    Plan Expected: position {}, velocity: {}, orientation: {}, last_pressed {}, timestep: {}".format(plan_position, plan_velocity,plan_orientation,plan_last_pressed,plan_expected_state["timestep"])
            # print "-"*50
            # print "    Plan Expected: "
            # for key, value in plan_expected_state['instances'][instance_id].iteritems():
            #     print key, ' : ', value
            # print "-"*50
        else:
            print "    Plan Expected: OBJECT MISSING"

        if game_next_existence:
            print "    Game Next: position {}, velocity: {}, orientation: {}, last_pressed {}, timestep: {}".format(game_next_position, game_next_velocity,game_next_orientation,game_next_last_pressed, game_next_state["timestep"])
            # print "-"*50
            # print "    Game Next:"
            # for key, value in game_next_state['instances'][instance_id].iteritems():
            #     print key, ' : ', value
            # print "-"*50
        else:
            print "    Game Next: OBJECT MISSING"


    def check_instance(self, state1, state2, object_key, pos_tol = 1, vel_tol = 1):
        '''
        Helper function that checks if an object (identified by object_key) has the same status (existence, position, velocity) in two states.
        '''

        if (object_key not in state1['instances']) and (object_key not in state2['instances']):
            return True

        if (object_key in state1['instances']) != (object_key in state2['instances']):
            return False

        a = state1['instances'][object_key]
        b = state2['instances'][object_key]

        vel1 = a['velocity']
        pos1 = a['position']
        vel2 = b['velocity']
        pos2 = b['position']

        if abs(vel1[0] - vel2[0]) > vel_tol:
            return False
        if abs(vel1[1] - vel2[1]) > vel_tol:
            return False
        if abs(pos1[0] - pos2[0]) > pos_tol:
            return False
        if abs(pos1[1] - pos2[1]) > pos_tol:
            return False
        return True


    def check_instance_inconsistent_existence(self, state1, state2, object_key):
        '''
        Helper function that checks if an object (identified by object_key) has the same
        status (existence) in two states.

        Args:
            state1:
            state2:
            object_key: object id in state.


        Returns:
            True, if existence is inconsistent. False otherwise.
        '''

        if (object_key not in state1['instances']) and (object_key not in state2['instances']):
            return False, None
        if (object_key in state1['instances']) and (object_key not in state2['instances']):
            return True, 'disappearance'
        if (object_key not in state1['instances']) and (object_key in state2['instances']):
            return True, 'appearance'
        # elif (object_key in state1['instances']) != (object_key in state2['instances']):
            # return True
        return False, None

    def check_instance_inconsistent_position(self, state1, state2, object_key, vel_tol = 1, pos_tol = 1):
        '''
        Helper function that checks if an object (identified by object_key) has the same status (existence, position, velocity) in two states.
        Args:
            state1:
            state2:
            object_key: object id in state.
            vel_tol:
            pos_tol:

        Returns:
            True, if position and velocity are inconsistent. False otherwise.
        '''
        ## If it's not in either state, there's no position inconsistency
        if object_key not in state1['instances'] or object_key not in state2['instances']:
            return False, 0.0
        a = state1['instances'][object_key]
        b = state2['instances'][object_key]

        dist = self.distance(a,b)

        vel1 = a['velocity']
        pos1 = a['position']
        vel2 = b['velocity']
        pos2 = b['position']

        if abs(vel1[0] - vel2[0]) > vel_tol:
            return True, dist
        if abs(vel1[1] - vel2[1]) > vel_tol:
            return True, dist
        if abs(pos1[0] - pos2[0]) > pos_tol:
            return True, dist
        if abs(pos1[1] - pos2[1]) > pos_tol:
            return True, dist
        return False, dist

    # NOTE: moved to helpers.
    def get_player_actions(self, game_desc, inputs):
        """Get actions from VGDL game description.
        FIXME: ruthless hardcoding. This could eventually be improvde.
        NOTE: This could probably go in some parser.
        TODO: move to helpers and recieve parameters.
        """
        actionset_name = None
        # game_desc = self.theories['best'].game_desc
        # inputs = self.scene._lexicon.inputs

        for c in game_desc["descriptions"]["classes"]:
            # found action set
            if actionset_name != None: break
            # no nesting
            if c["name"] == "Player":
                actionset_name = c["props"]["actionset"]["name"]
                break
            # 2 level nesting
            for sc in c["children"]:
                if sc["name"] == "Player":
                    actionset_name = sc["props"]["actionset"]["name"]
                    break

        actions = set()
        actions.add(None)
        for actionset in game_desc["descriptions"]["action_sets"]:
            if actionset["name"] == actionset_name:
                for mapping in actionset["mappings"]:
                    for a in mapping["inputs"]:
                        actions.add(inputs[a])
        return list(actions)

    def extract_base_classes_from_class_tree(self, class_tree):
        ## Throwaway function to deal with the fact that currently the game_desc is nested. Eventually we'll be creating our own game_desc with no nesting so this won't be necessary
        classes = []
        for element in class_tree:
            if element['children']:
                classes.extend(self.extract_base_classes_from_class_tree(element['children']))
            else:
                classes.append(element['name'])
        return classes

    def filter_actions(self, state, class_of_interest, AVAILABLE_ACTIONS, discrete_game, in_rollout=False):
        """DEPRECATED: switched to pop shooting from the list.

        Reduce the action space given that some conditions in the world are met.

        The idea is to constrain the action space of the agent if certain conditions in
        enviorment are met for certain games. This is expert knowledge that helps
        achieve a more efficient planning procedure for certain games.

            Games
            Breakout: When ball is going up do None action.
            Aliens:

        Args:
            state: current state.

        Return:
            change_actions: flag that indicates whether to change actions.
            _actions: new set of available actions for node expansion.
        ----------
        NOTE: are going to have acces to the name we are playing?
        NOTE: Add filters for different games.
        TODO: We need to stop hard coding.
        """
        # filters
        action_filter={
            0: [None,],
            1: [control.Keyboard.K_RIGHT,control.Keyboard.K_LEFT,None,],
            2: [control.Keyboard.K_UP,control.Keyboard.K_DOWN,None,],
        }

        if FLAGS.game_name in ['breakout', 'breakout3']:
            if in_rollout:
                return True,  action_filter[0]
            if self.not_worth_planning(
                state, class_of_interest, AVAILABLE_ACTIONS, discrete_game
            ):
                return True, action_filter[0]
            return True, action_filter[1]

        elif FLAGS.game_name in ['aliens']:
            if in_rollout:
                return True,  action_filter[1]


        # base case: no actions to change
        return False, None

    def get_moving_axis(self, AVAILABLE_ACTIONS):
        # define axis
        x_axis = {"actions": {control.Keyboard.K_RIGHT, control.Keyboard.K_LEFT},
                  "active": False}
        y_axis = {"actions": {control.Keyboard.K_DOWN, control.Keyboard.K_UP},
                  "active": False}

        # evaluate if axis is active
        if x_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
            x_axis["active"] = True
        if y_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
            y_axis["active"] = True

        active_axis = []
        for axis in [x_axis, y_axis]:
            if axis["active"]:
                active_axis.append(axis)

        return active_axis

    def not_worth_planning(self, state, class_of_interest, AVAILABLE_ACTIONS, discrete_game):
        """Return True for doing plan. False otherwise.

        Check for 2 conditions:
            (1) Continous game.
            (2) object of interest is moving along the perpendicular axis to the
                player's control axis and towards the player.
        """
        # base case: this conditions are not aplicable to discrete games
        if discrete_game:
            return False
        # NOTE: PT1 check axis
        # define axis
        x_axis = {"actions": {control.Keyboard.K_RIGHT, control.Keyboard.K_LEFT},
                  "active": False}
        y_axis = {"actions": {control.Keyboard.K_DOWN, control.Keyboard.K_UP},
                  "active": False}

        # evaluate if axis is active
        if x_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
            x_axis["active"] = True
        if y_axis["actions"].issubset(set(AVAILABLE_ACTIONS)):
            y_axis["active"] = True

        player = self.get_instances_in_state(state, "Player").values()[0]

        # NOTE: PT2 moving along axis
        for elem in class_of_interest:
            instance = self.get_instances_in_state(state, elem).values()[0]

            if x_axis["active"]:
                if player["position"][1] - instance["position"][1] > 0:
                    # positive means agent is on top of ball
                    if instance['velocity'][1] <= 0:
                        return True
                elif player["position"][1] - instance["position"][1] != 0:
                    # negative it means agent is below of ball
                    if instance['velocity'][1] >= 0:
                        return True

            if y_axis["active"]:
                if player["position"][0] - instance["position"][0] > 0:
                    # positive means its to the left
                    if instance['velocity'][0] <= 0:
                        return True
                elif player["position"][0] - instance["position"][0] != 0:
                    # negative it means it is to the right
                    if instance['velocity'][0] >= 0:
                        return True

        return False

    # def is_discrete_game(self, continuous_games=["breakout", "breakout3",
    #                                              "breakout_side", "breakout_inverse"]):
    #     if FLAGS.game_name in continuous_games:
    #         return False
    #     return True

    def get_object_name(self, instance_id, state):
        if instance_id not in state["instances"].keys():
            return None
        return state["instances"][instance_id]["name"]
