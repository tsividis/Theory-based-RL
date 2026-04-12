"""
parser.py
-----
This parser takes in a game description from the theory object of any game and can
output four different types of parameters that are used as input in the subheuristic
objects.

======
NOTE(JP): Extract all classes in custom games.

    >>> all_classes = reduce(
        lambda a, b: a + b,
        [class_dict["children"] for class_dict in game_desc["descriptions"]["classes"]],
        [],  # return this value when above list is empty
    )
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

from typing import List
from functools import reduce
from itertools import product
from collections import defaultdict
from inference.theory import Theory
from IPython import embed

#####################
#                   #
#     Constants     #
#                   #
#####################

INTERACTION_NAMES = [
    "Collision",
    "StartCollision",
    "EndCollision",
    "Adjacent",
    "GridAdjacent",
    "GridOverlap",
]

KILL_NAMES = ["Kill", "KillAll"]
COUNT_NAMES = ["InstanceCount"]
DYNAMIC_OBJECT_NAMES = ["Dynamic"]
EMISSION_ACTION_NAMES = [
    "PlaceObjectAccordingToOrientation",
    "PlaceOnAllSides",
    "PlaceObject",
    "PlaceObjectNoOrientationWithDirection"
]

PLAYER_CONTROLLERS = [
    "Keyboard", "CooldownKeyboard", "DampingKeyboard",
    "DampingCooldownKeyboard", "DampingAlternatingKeyboard"
]
MOVING_CONTROLLERS = ["Walker", "ChaserController", "Random"]
RANDOM_CONTROLLERS = ["ChaserController", "Random"]



#####################
#                   #
#      parsers      #
#                   #
#####################


def create_rule_classifier(rule_property, rule_condition):
    """create_rule_classifier creates a generic rule classifier

    Create a function. A rule classifier that returns True when the rule property
    satisfies rule condition False in any other case.

    Args:
        rule_property : LambdaType
            defines the property of the rule (e.g. conditions, effects) based on which the classifier should make its
            decision
        get_property_value : LambdaType
            defines the function that will go from the property to the value that the classifier will use (e.g. the name
            of a condition, the first parameter of an effect)

    Return:
        classifier : LambdaType
            function that goes from a rule to a bool
    """
    return lambda rule: rule_condition(rule_property(rule))


def instance_count_params(game_desc, termination_condition="WinGame"):
    """Generate list of parameters for count subgoals

    This function takes in a game description and outputs a list of tuples, each tuple
    is associated with a rule that satisifies:
    (1) having a count condition.
    (2) having a termination condition effect.

    Internal filters used in function:
        condition_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have counting condition ,
                        1: Rule has at least one condition in count_name}
        effect_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have termination condition ,
                        1: Rule has termination condition}

    Args:
        game_desc: game description, element of a theory. #NOTE: confusing.
        termination_condition: string of termination condition.

    Return:
        A list of tuples with parameters of count conditions that satisfy condition and
        effect filters.
    -----
        Typical usage example:

        game_desc = {
            'description': {
                'rules' : [{'conditions': [{'name': 'InstanceCount',
                            'params': ['Block', 0.0, 'eq'],
                            'sign': 'pos'}],
                        'effects': [{'name': 'WinGame', 'params': []}],
                        'flag': 1,
                        'selector': None}]
            }
        }
        >>> first_order_params = instance_count_params(game_desc)
        >>> first_order_params
        [('Block', 0.0, 'eq')]
    """
    rules = game_desc["descriptions"]["rules"]

    condition_filter = create_rule_classifier(
        lambda rule: rule["conditions"],
        lambda conditions: any(
            [condition["name"] in COUNT_NAMES for condition in conditions]
        ),
    )
    effect_filter = create_rule_classifier(
        lambda rule: rule["effects"],
        lambda effects: any(
            [effect["name"] == termination_condition for effect in effects]
        ),
    )

    return [
        tuple(rule["conditions"][0]["params"])
        for rule in rules
        if condition_filter(rule) and effect_filter(rule)
    ]


def interaction_params(game_desc, termination_condition="WinGame"):
    """Generate list of parameters for

    This function takes in a game description and outputs a list of tuples, each tuple
    is associated with a rule that satisifies:
    (1) having a interaction condition. Check INTERACTION_NAMES.
    (2) having a termination condition effect.

    Internal filters used in function:
        condition_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have interaction condition ,
                        1: Rule has at least one condition in INTERACTION_NAMES}
        effect_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have termination condition ,
                        1: Rule has termination condition}

    Args:
        game_desc: game description, element of a theory.
        termination_condition: string of termination condition.

    Returns:
        A list of tuples with parameters of interaction conditions that satisfy
        condition and effect filters.
    -----
        Typical output dict example:

        game_desc = {
            'description': {
                'rules' : ...
            }
        }
        >>> lose_second_order_params = interaction_params(game_desc, "LoseGame")
        >>> lose_second_order_params
        [('BottomBarrier', 'Ball')]
    """
    rules = game_desc["descriptions"]["rules"]
    condition_filter = create_rule_classifier(
        lambda rule: rule["conditions"],
        lambda conditions: any(
            [condition["name"] in INTERACTION_NAMES for condition in conditions]
        ),
    )
    effect_filter = create_rule_classifier(
        lambda rule: rule["effects"],
        lambda effects: any(
            [effect["name"] == termination_condition for effect in effects]
        ),
    )

    return [
        tuple(rule["conditions"][0]["params"])
        for rule in rules
        if condition_filter(rule) and effect_filter(rule)
    ]

def reward_interaction_params(game_desc, termination_condition="Reward"):
    """Generate list of parameters for

    This function takes in a game description and outputs a list of tuples, each tuple
    is associated with a rule that satisifies:
    (1) having a interaction condition. Check INTERACTION_NAMES.
    (2) having a termination condition effect.

    Internal filters used in function:
        condition_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have interaction condition ,
                        1: Rule has at least one condition in INTERACTION_NAMES}
        effect_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have termination condition ,
                        1: Rule has termination condition}

    Args:
        game_desc: game description, element of a theory.
        termination_condition: string of termination condition.

    Returns:
        A list of tuples with parameters of interaction conditions that satisfy
        condition and effect filters.
    -----
        Typical output dict example:

        game_desc = {
            'description': {
                'rules' : ...
            }
        }
        >>> lose_second_order_params = interaction_params(game_desc, "LoseGame")
        >>> lose_second_order_params
        [('BottomBarrier', 'Ball')]
    """
    rules = game_desc["descriptions"]["rules"]
    condition_filter = create_rule_classifier(
        lambda rule: rule["conditions"],
        lambda conditions: any(
            [condition["name"] in INTERACTION_NAMES for condition in conditions]
        ),
    )
    effect_filter = create_rule_classifier(
        lambda rule: rule["effects"],
        lambda effects: any(
            [
                effect["name"] == termination_condition
                and effect["params"][0] > 0
                for effect in effects
            ]
        ),
    )

    return [
        tuple(rule["conditions"][0]["params"])
        for rule in rules
        if condition_filter(rule) and effect_filter(rule)
    ]


def destructible_classes(game_desc):
    """
    TODO: his function just looks at instance count win rules, and then..
    FIXME: Same thing as interaction_params...
    """
    # NOTE(JP): Used in custom games.
    # all_classes = reduce(
    #     lambda a, b: a + b,
    #     [class_dict["children"] for class_dict in game_desc["descriptions"]["classes"]],
    #     [],  # return this value when above list is empty
    # )
    all_classes = game_desc["descriptions"]["classes"]

    rules = game_desc["descriptions"]["rules"]

    kill_condition_pairs = defaultdict(lambda:[])
    for rule in rules:
        interaction_conditions = [
            condition["params"]
            for condition in rule["conditions"]
            if condition["name"] in INTERACTION_NAMES
        ]
        kill_effects = [
            effect["params"][0]
            for effect in rule["effects"]
            if effect["name"] in KILL_NAMES
        ]
        if len(interaction_conditions) and len(kill_effects):
            kill_condition_pairs[kill_effects[0]].append(tuple(interaction_conditions[0]))

    kill_condition_pairs = [tuple((k, v)) for k, v in kill_condition_pairs.items()]
    return kill_condition_pairs

def destructible_by_us_classes(game_desc, classes_of_interest):
    """
    """
    # NOTE(JP): Used in custom games.
    # all_classes = reduce(
    #     lambda a, b: a + b,
    #     [class_dict["children"] for class_dict in game_desc["descriptions"]["classes"]],
    #     [],  # return this value when above list is empty
    # )
    all_classes = game_desc["descriptions"]["classes"]

    rules = game_desc["descriptions"]["rules"]

    kill_condition_pairs = defaultdict(lambda:[])
    for rule in rules:
        interaction_conditions = [
            condition["params"]
            for condition in rule["conditions"]
            if condition["name"] in INTERACTION_NAMES
        ]
        kill_effects = [
            effect["params"][0]
            for effect in rule["effects"]
            if effect["name"] in KILL_NAMES
        ]

        # check that at least we have once class of interest in the classes involved in the condition

        flag = False
        for class_name in interaction_conditions[0]:
            flag |= class_name in classes_of_interest

        if len(interaction_conditions) and len(kill_effects) and flag:
            kill_condition_pairs[kill_effects[0]].append(tuple(interaction_conditions[0]))


    kill_condition_pairs = [tuple((k, v)) for k, v in kill_condition_pairs.items()]
    return kill_condition_pairs

def subgoal_gradient(game_desc, termination_condition="WinGame"):
    """
    TODO: his function just looks at instance count win rules, and then..
    FIXME: Same thing as interaction_params...
    """

    considered_classes = [
        [params[0]]
        for params in instance_count_params(
            game_desc, termination_condition=termination_condition
        )
    ]

    rules = game_desc["descriptions"]["rules"]

    condition_filter = create_rule_classifier(
        lambda rule: rule["conditions"],
        lambda conditions: any(
            [condition["name"] in INTERACTION_NAMES for condition in conditions]
        ),
    )
    effect_filter = create_rule_classifier(
        lambda rule: rule["effects"],
        lambda effects: any(
            [
                (effect["name"], effect["params"])
                in list(product(KILL_NAMES, considered_classes))
                for effect in effects
            ]
        ),
    )

    return [
        tuple(rule["conditions"][0]["params"])
        for rule in rules
        if condition_filter(rule) and effect_filter(rule)
    ]


def player_collision_params(game_desc):
    """Generate list of object classes that can collide with a player

    This function takes in a game description and outputs  list of the name of the
    object classes that can collide with a player:
        (1) having a interaction condition. Check INTERACTION_NAMES.
        (2) having a termination condition effect.

    Internal filters used in function:
        player_filter: LambdaType
            fn(all_classes)-> {0: object is not a player,
                                1: object is a player}
        mask_filter: LambdaType
            fn(all_classes)-> {0: object doesn't have same mask as player,
                                1: object does have same mask as player}

    Args:
        game_desc: game description, element of a theory.

    Returns:
        A list of the name of the class of objects that can collide with a player.
    -----
        Typical output dict example:

        breakout_theory = ...
        >>> collision_params = player_collision_params(breakout_theory)
        >>> collision_params
        ['Ball']

    """
    def is_collision_allowed(mask1, mask2):
        """Determine if a collision allowed between two masks.
        """
        return bool((int(mask1) >> 1) & (int(mask2) >> 1))  # drop right most bit and compare

    all_classes = game_desc["descriptions"]["classes"]

    dynamic_objects = [
        class_dict
        for class_dict in game_desc["descriptions"]["classes"]
        if class_dict["props"]["body"]["name"] in DYNAMIC_OBJECT_NAMES
    ]
    _player_classes = player_classes(game_desc)
    player_filter = create_rule_classifier(
        lambda obj_dict: obj_dict, lambda x: x["name"] in _player_classes,
    )
    player_objs = [obj_dict for obj_dict in all_classes if player_filter(obj_dict)]

    if len(player_objs) == 0:
        return []

    # assumption: only one player sprite
    player_mask = player_objs[0]["props"]["mask"]

    # get objects with the player mask that aren't the player
    mask_filter = create_rule_classifier(
        lambda obj_dict: obj_dict,
        lambda x: is_collision_allowed(x["props"]["mask"], player_mask)
        and x["name"] not in _player_classes,
    )

    return [
        class_dict["name"] for class_dict in dynamic_objects if mask_filter(class_dict)
    ]


def player_emit_params(game_desc):
    """Generate list of object classes that the player can emit

    This function takes in a game description and outputs list of the name of the
    object classes that the player can emit, i.e. being the param in an action
    whose name is in EMISSION_ACTION_NAMES

    Args:
        game_desc: game description, element of a theory.

    Returns:
        A list of the name of the class of objects that the player can emit.
    -----
    Typical output dict example:

        breakout_theory = ...
        >>> collision_params = player_emit_params(breakout_theory)
        >>> collision_params
        ['Ball']
    """
    all_classes = game_desc["descriptions"]["classes"]

    _player_classes = player_classes(game_desc)
    player_filter = create_rule_classifier(
        lambda obj_dict: obj_dict, lambda x: x["name"] in _player_classes,
    )
    player_actionsets = [obj_dict["props"]["actionset"]["name"] for obj_dict in all_classes if player_filter(obj_dict)]

    all_emitted_objects = [
        action["params"][0] # NOTE(JP): assumes that class name is parameter 0.
        for action_set in game_desc["descriptions"]["action_sets"]
        for mapping in action_set["mappings"]
        for action in mapping["actions"]
        if action["name"] in EMISSION_ACTION_NAMES and action_set["name"] in player_actionsets
    ]

    return list(set(all_emitted_objects))


def get_moving_classes(game_desc):

    all_classes = game_desc["descriptions"]["classes"]

    moving_controllers = []
    for c in all_classes:
        if "controller" in c["props"].keys():
            if c['props']['controller']['name'] in MOVING_CONTROLLERS:
                moving_controllers.append(c['name'])

    dynamic_objects = [
        class_dict
        for class_dict in game_desc["descriptions"]["classes"]
        if class_dict["props"]["body"]["name"] in DYNAMIC_OBJECT_NAMES
    ]

    dynamic_objects = [c['name'] for c in dynamic_objects if c['name']!='Player']

    return list(set(moving_controllers + dynamic_objects))


def get_all_classes(game_desc):
    classes = game_desc["descriptions"]["classes"]
    all_classes = [c['name'] for c in classes]
    return all_classes


def unpredictable_classes(game_desc):
    """Get unpredictable object classes from description.

    Go through all classes and if controller is of the unpredictable type
    (ChaserController and Random) then add it list of unpredictable classes.

    Args:
        game_desc: game description, element of a theory.

    Returns:
        A list of object classes that behave unpredictably.
    -----
    """
    all_classes = game_desc["descriptions"]["classes"]

    unpredictable = []
    for c in all_classes:
        if "controller" in c["props"].keys():
            if c['props']['controller']['name'] in RANDOM_CONTROLLERS:
                unpredictable.append(c['name'])

    return unpredictable

def dangerous_classes(game_desc):
    """Get dangerous object classes for Player from description.

    This function takes in a game description and outputs a list classes that are
    dangerous for player.
    (1) having a interaction condition. Check INTERACTION_NAMES.
    (2) having a killing condition effect applied to Player.

    Internal filters used in function:
        condition_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have interaction condition ,
                        1: Rule has at least one condition in INTERACTION_NAMES}
        effect_filter: LambdaType
            fn(rule)-> {0: Rule doesn't have termination condition ,
                        1: Rule has Player killing condition}

    Args:
        game_desc: game description, element of a theory.

    Returns:
        A list with pairs of classes that include a dangerous class and a player class.
    -----
    """
    rules = game_desc["descriptions"]["rules"]
    _player_classes = player_classes(game_desc)
    effect_filter = create_rule_classifier(
        lambda rule: rule["effects"],
        lambda effects: any(
            [effect["name"] in KILL_NAMES and set(effect["params"]).issubset(set(_player_classes))
            for effect in effects]
        ),
    )

    condition_filter = create_rule_classifier(
        lambda rule: rule["conditions"],
        lambda conditions: any(
            [condition["name"] in INTERACTION_NAMES for condition in conditions]
        ),
    )

    dangerous_classes = reduce(
        lambda a, b: a + b,
            [
                rule["conditions"][0]["params"]
                for rule in rules
                if condition_filter(rule) and effect_filter(rule)
            ],
        [],
    )

    dangerous_pairs = []
    for agent in _player_classes:
        for dangerous_class in dangerous_classes:
            if dangerous_class not in _player_classes:
                pair = tuple(sorted([agent, dangerous_class]))
                dangerous_pairs.append(pair)

    return list(set(dangerous_pairs))

def player_classes(game_desc):
    """Find potential player classes.
    """
    all_classes = game_desc["descriptions"]["classes"]
    player_classes = []
    for clazz in all_classes:
        if "controller" in clazz["props"].keys():
            controller_name = clazz["props"]["controller"]["name"]
            if controller_name in PLAYER_CONTROLLERS:
                player_classes.append(clazz["name"])
    return player_classes


def does_class_have_continuous_motion(game_desc, class_name):
    """
    Decide whether class has continuous motion.
    """
    all_classes = game_desc["descriptions"]["classes"]
    class_of_interest = None
    for clazz in all_classes:
        if clazz["name"] == class_name:
            class_of_interest = clazz

    if class_of_interest == None:
        # print "Class not found in game description: {}".format(class_name)
        return False

    if "actionset" not in class_of_interest["props"].keys():
        # print "No action set: {}".format(class_name)
        return False

    action_set_name = class_of_interest["props"]["actionset"]["name"]
    all_action_sets = game_desc["descriptions"]["action_sets"]

    for action_set in all_action_sets:
        if action_set["name"] == action_set_name:
            action_set_of_interest = action_set
            mappings = action_set["mappings"]

    continuous_motion = True

    for mapping in mappings:
        for action in mapping["actions"]:
            if action["name"] == "SetVelocity":
                stop_motion_params = bool(action["params"][0] == 0) and bool(action["params"][1] == 0)
                if stop_motion_params:
                    continuous_motion = False

    return continuous_motion


def find_ball_bullet_class(game_desc):
    """finds classes for ball and bullet objects, if any

    -----
    NOTE(JP): thins function should live here.
    NOTE(JP): why not create two classes one that looks for balls and another one for bullets?
    """

    def dfs(class_name, game_desc):
        """find theory object for given class
        """
        def helper(nodes):
            for node in nodes:
                if node["name"] == class_name:
                    return node

                if "children" in node and len(node["children"]):
                    rv = helper(node["children"])
                    if rv:
                        return rv

        return helper(game_desc["descriptions"]["classes"])

    def check_controller(game_desc, class_name, controller_name):
        node = dfs(class_name, game_desc)

        learned_controller = None
        if "controller" not in node['props']:
            learned_controller = None
        else:
            learned_controller = node['props']['controller']['name']

        return learned_controller == controller_name

    def is_bullet(obj, agent_obj, state, bullet_spawn_distance_thresh):
        """check if
            a) walker controlled
            b) position near agent
            c) velocity away from agent
        """
        # walker controlled
        if not check_controller(obj['class_name'], 'Walker'):
            return False

        # position near agent
        op = np.array(obj['position'])
        ap = np.array(agent_obj['position'])
        if np.linalg.norm(op - ap) > bullet_spawn_distance_thresh:
            return False

        # velocity away from agent
        ov = np.array(obj['forward_velocity'])
        if np.linalg.norm(op + ov - ap) < np.linalg.norm(op - ap):
            return False

        return True, op - ap

    def is_ball(obj, s):
        """check if
            a) None controlled
            b) velocity not zero on any axis
            c) velocity is downward
        """
        # none controlled
        if not check_controller(obj['class_name'], None):
            return False

        # velocity not zero on any axis
        if obj['forward_velocity'][0] == 0 or obj['forward_velocity'][1] == 0:
            return False

        # velocity is downward
        if obj['forward_velocity'][1] > 0:
            return False

        return True

    # clear up object class dict
    bullet_possible = True
    ball_possible = True

    # agent class is whatever's keyboard controlled
    if self.inference.property_detector.best_keyboard_controller_ever != {}:
        agent_class = self.inference.property_detector.best_keyboard_controller_ever['class_name']
    else:
        # no agent, so can't find bullet
        bullet_possible = False

    # search for ball or bullet classes
    gap = 2
    ball_candidates = []
    bullet_candidates = []

    for t, (s, a) in enumerate(self.interpolated_sah[gap:]):
        if self.interpolated_sah[t-gap][1] != 32:
            # space was not pressed at prev state: reject
            continue

        # find agent object at current state (for bullet)
        if bullet_possible:
            agent_obj = [obj for id_, obj in s['instances'].items() if str(obj['class_name']) == agent_class]
            if agent_obj != []:
                agent_obj = agent_obj[0]
            else:
                agent_obj = None

        # find objects that: a) spawned now, b) is bullet, c) is ball:
        prev_state = self.interpolated_sah[t-gap][0]
        for id_, obj in s['instances'].items():

            # spawned now
            if id_ in prev_state['instances']:
                # object was not spawned now: reject
                continue

            # is bullet
            if bullet_possible and agent_obj != None:
                is_b, pos_from_agent = is_bullet(obj, agent_obj, s, bullet_spawn_distance_thresh=5)
                if is_b:
                    bullet_candidates.append((
                        obj['class_name'], pos_from_agent, obj['walking_direction']))

            # is ball
            if ball_possible:
                if is_ball(obj, s):
                    vx, vy = obj['forward_velocity']
                    ball_candidates.append((
                        obj['class_name'], obj['forward_velocity'], "0"))

    # log candidates
    logging.debug("ball_candidates: {}\nbullet_candidates: {}".format(ball_candidates, bullet_candidates))

    # decide from candidates if there is really a ball or bullet
    # check if all candidates have the same class
    if len(set([c[0] for c in ball_candidates])) != 1:
        ball_possible = False

    if len(set([c[0] for c in bullet_candidates])) != 1:
        bullet_possible = False

    # check for no possibles and all possibles
    if not (ball_possible or bullet_possible):
        return

    if ball_possible and bullet_possible:
        # take whichever has more candidates
        if len(bullet_possible) >= len(ball_possible):
            ball_possible = False
        else:
            bullet_possible = False

    # set object class dict
    if ball_possible:
        self.object_classes = {}
        self.object_classes['ball_class'] = ball_candidates[0]
        return
    if bullet_possible:
        self.object_classes = {}
        self.object_classes['bullet_class'] = bullet_candidates[0]
        return


#####################
#                   #
#       main        #
#                   #
#####################

# if __name__ == "__main__":
#     import ipdb

#     theory_filename = "examples/aliens/aliens.vgdl"
#     # theory_filename = "examples/pacman/pacman.vgdl"
#     agent_theory = Theory(base_desc_filename=theory_filename)
#     game_desc = agent_theory.game_desc
#     # print unpredictable_classes(game_desc)
#     # ipdb.set_trace()

#     emitted_objects = player_emit_params(game_desc)

#     collision_params = player_collision_params(game_desc)
#     logging.info(collision_params)

#     first_order_params = instance_count_params(game_desc)
#     second_order_params = interaction_params(game_desc) + subgoal_gradient(game_desc)
#     logging.info(first_order_params)
#     logging.info(second_order_params)

#     lose_first_order_params = instance_count_params(
#         game_desc, termination_condition="LoseGame"
#     )
#     lose_second_order_params = interaction_params(
#         game_desc, termination_condition="LoseGame"
#     ) + subgoal_gradient(game_desc, termination_condition="LoseGame")

#     logging.info(lose_first_order_params)
#     logging.info(lose_second_order_params)

#     logging.info(destructible_classes(game_desc))

#     embed()

#     # all_second_order_params = interaction_params(game_desc)

#     # ipdb.set_trace()

if __name__ == "__main__":
    import ipdb
    import json

    filename = "/Users/j/repos/tbrl/VGTranspiler/experiments/Carnival/2020.12.03/2020.12.03_13.10.26_play_atari_curriculum/game_descriptions/Carnival_2000_25_step-1060.json"
    game_desc = json.load(open(filename,))

    logging.info("*" * 100)

    var_player_classes = player_classes(game_desc)
    print "player_classes"
    print var_player_classes

    var_things_we_shoot = player_emit_params(game_desc)
    print "things_we_shoot"
    print var_things_we_shoot

    var_moving_classes = get_moving_classes(game_desc)
    print "moving_classes"
    print var_moving_classes

    var_dangerous_classes = dangerous_classes(game_desc)
    print "dangerous_classes"
    print var_dangerous_classes

    var_unpredictable_classes = unpredictable_classes(game_desc)
    print "unpredictable_classes"
    print var_unpredictable_classes

    logging.info("*" * 100)

    all_classes = game_desc["descriptions"]["classes"]
    for clazz in all_classes:
        print "Class {} Continuous motion: {}".format(
            clazz["name"],
            does_class_have_continuous_motion(game_desc, clazz["name"])
        )

    embed()
