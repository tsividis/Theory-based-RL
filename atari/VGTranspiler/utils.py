"""
utils.py
-----
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from copy import deepcopy
import os
import json

# Third party
from absl import logging
from absl import flags
from git import Repo
import numpy as np
import pprint as pprint

# Local
from inference.theory import Theory
from inference.join_game_description import join_game_descriptions
from vgengine.systems import control

FLAGS = flags.FLAGS

# Environment Action Space
# -----

def get_useful_actions(env):
    """Return a constrained canonical movement gym action space for a game.

    A canonical action space is composed of actions that have only 1 effect. For example,
    "UP" is a canonical action but "UP & LEFT" is not because it moves the agent along
    two different dimensions.
    """

    # dict that gym atari envs use to map keywords to keys
    KEYWORD_TO_KEY = {
        'UP':      ord('w'),
        'DOWN':    ord('s'),
        'LEFT':    ord('a'),
        'RIGHT':   ord('d'),
        'FIRE':    ord(' '),
    }

    key_action_map = env.get_keys_to_action() # get dict of keycode to action
    useful_keycodes = list(set([i for t in key_action_map.keys() for i in t])) # keycodes that make a difference
    action_meanings = env.get_action_meanings() # get meaning of action ids for game
    useful_actions = [KEYWORD_TO_KEY.keys()[KEYWORD_TO_KEY.values().index(i)] for i in useful_keycodes] # action names that make a diff
    useful_actions += ["NOOP"] # NOTE: Add NONE action
    useful_action_ids = [env.get_action_meanings().index(i) for i in useful_actions] # action ids that make a diff

    return useful_action_ids


def vgdl_to_gym(actions, env):
    """
    NOTE(JP): Rename 'meaning'.
    """
    gym_to_meaning = {i: meaning for i, meaning in enumerate(env.get_action_meanings())}
    meaning_to_gym = {v: k for k, v in gym_to_meaning.iteritems()}

    if env.spec.id[:4] == 'Pong':
        # HACK (Ajay): Fix action directions for pong
        meaning_to_vgdl = {
            'NOOP': None,
            'UP': control.Keyboard.K_RIGHT,
            'DOWN': control.Keyboard.K_LEFT,
            'LEFT': control.Keyboard.K_DOWN,
            'RIGHT': control.Keyboard.K_UP,
            'FIRE': control.Keyboard.K_SPACE,
        }
    else:
        meaning_to_vgdl = {
            'NOOP': None,
            'UP': control.Keyboard.K_UP,
            'DOWN': control.Keyboard.K_DOWN,
            'LEFT': control.Keyboard.K_LEFT,
            'RIGHT': control.Keyboard.K_RIGHT,
            'FIRE': control.Keyboard.K_SPACE,
        }
    vgdl_to_meaning = {v: k for k, v in meaning_to_vgdl.iteritems()}

    meaning = [vgdl_to_meaning[int(a) if a != None else a] for a in actions]
    gym_action = [meaning_to_gym[m] for m in meaning]
    return gym_action

def gym_to_vgdl(actions, env):
    return [translate_action(a, env) for a in actions]

def translate_action(action, env):
    """Translate action from gym to VGDL.

    Args:
        action (int): index for env.get_action_meanings().
        env (Obj): gym environment object.
    Returns:
        int: VGDL key code.
    """
    if env.spec.id[:4] == 'Pong':
        # HACK (Ajay): Fix action directions for pong
        gym_to_vgdl = {
            'NOOP': None,
            'UP': control.Keyboard.K_RIGHT,
            'DOWN': control.Keyboard.K_LEFT,
            'LEFT': control.Keyboard.K_DOWN,
            'RIGHT': control.Keyboard.K_UP,
            'FIRE': control.Keyboard.K_SPACE,
        }
    else:
        gym_to_vgdl = {
            'NOOP': None,
            'UP': control.Keyboard.K_UP,
            'DOWN': control.Keyboard.K_DOWN,
            'LEFT': control.Keyboard.K_LEFT,
            'RIGHT': control.Keyboard.K_RIGHT,
            'FIRE': control.Keyboard.K_SPACE,
        }
    vgdl_to_gym = {v: k for k, v in gym_to_vgdl.iteritems()}
    keyword = env.get_action_meanings()[action]

    return gym_to_vgdl[keyword]


#####################
#                   #
#    functions      #
#                   #
#####################

def are_equal(object_1, object_2):
    """Compares two objects and returns wether they are equal, the objects can contain:
        - Lists
        - Dictionaries
        - Numpy arrays
        - Any other data type with native '==' support
    The function iterates recursively inside of the dictionary and list structure,
    there's no limit in the depth of the object.
    """
    def compare_iterable(object_1, object_2):
        if len(object_1) != len(object_1):
            return False

        if type(object_1) == dict:
            if sorted(object_1.keys()) != sorted(object_2.keys()):
                return False

        for value_1, value_2 in zip(object_1, object_2):

            if type(object_1) == dict:
                key = value_1  # Usually dictionaries are not ordered by key
                value_1 = object_1[key]
                value_2 = object_2[key]

            if not are_equal(value_1, value_2):
                return False

        return True

    def compare_numpy(object_1, object_2):
        equals = object_1 == object_2
        return equals.all()

    if type(object_1) != type(object_2):
        return False
    if type(object_1) in [list, dict]:
        return compare_iterable(object_1, object_2)
    if type(object_1) == np.ndarray:
        return compare_numpy(object_1, object_2)
    else:
        return object_1 == object_2


def assert_timestep_flags():
    assert FLAGS.action_burn > 0, \
        "Need at least 1 random action in order to run ControllerSearch initialization."
    assert FLAGS.class_burn >= 15, \
        "Need at least 15 random action in order to run ControllerSearch initialization."
    burn_steps = FLAGS.action_burn - FLAGS.class_burn
    assert FLAGS.num_timesteps - burn_steps  > 0, \
        "At least {} timesteps are required.".format(burn_steps)

def print_experiment_configuration(agent):
    '''Print descriptive summary of EMPA Agent configuration.'''

    print'\nFYI: you are having an EMPA agent play this game! (see .vgdl file to change this)'
    print'*'*100
    print 'Details of EMPA configuration'
    print 'Game: {}\n'.format(FLAGS.game_name)
    print "Number of timesteps: {}".format(FLAGS.num_timesteps)

    total_burn = FLAGS.class_burn + FLAGS.generic_burn + FLAGS.action_burn
    print "Total burn: {}".format(total_burn)
    print "    Generic burn: {}".format(FLAGS.generic_burn)
    print "    Class burn: {}".format(FLAGS.class_burn)
    print "    Action burn: {}".format(FLAGS.action_burn)

    print "\nPerception"
    print "RAM: {}".format(FLAGS.ram)

    print "\nINFERENCE"
    print "Recalculate steps RL: {}".format(agent.MODEL_LEARNER_PARAMS["recalculate_steps"])
    print "Recalculate steps CS: {}".format(agent.PROPERTY_DETECTOR_PARAMS["recalculate_steps"])
    print "Number of effective evidence steps to consider CS: {}".format(
        agent.PROPERTY_DETECTOR_PARAMS["effective_evidence_window"]
    )

    print "\nPLANNER"
    print 'Search type: {}'.format(agent.heuristic_params["search"])
    print 'Budget: {}'.format(agent.metacontroller.get_planning_budget())
    print'*'*100


def write_config_file(agent):
    """
    TODO(JP): add a json dump with hyper parameters for empa.
    """
    outpath = "experiments/{}/{}/{}/{}/".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)

    if not os.path.exists(outpath):
        os.makedirs(outpath)

    f = open(outpath+"config.txt", "w")
    f.write( "\n"+'*'*50)
    f.write( '\nDetails of EMPA configuration')
    f.write( '\nGame: {}\n'.format(FLAGS.game_name))
    f.write( "\nNumber of timesteps: {}".format(FLAGS.num_timesteps))

    total_burn = FLAGS.class_burn + FLAGS.generic_burn + FLAGS.action_burn
    f.write( "\nTotal burn: {}".format(total_burn))
    f.write( "\n    Class burn: {}".format(FLAGS.class_burn))
    f.write( "\n    Generic burn: {}".format(FLAGS.generic_burn))
    f.write( "\n    Action burn: {}".format(FLAGS.action_burn))
    f.write( "\nLoad theory: {}".format(FLAGS.load_theory))

    f.write( "\n\nPerception")
    f.write( "\nRAM: {}".format(FLAGS.ram))

    f.write( "\n\nINFERENCE")
    f.write( "\nRecalculate steps RL: {}".format(agent.MODEL_LEARNER_PARAMS["recalculate_steps"]))
    f.write( "\nRecalculate steps CS: {}".format(agent.PROPERTY_DETECTOR_PARAMS["recalculate_steps"]))
    f.write(
        "\nNumber of effective evidence steps to consider CS: {}".format(
            agent.PROPERTY_DETECTOR_PARAMS["effective_evidence_window"]
        )
    )

    f.write( "\n\nPLANNER")
    f.write( '\nSearch type: {}'.format(agent.heuristic_params["search"]))
    f.write( '\nBudget: {}'.format(agent.metacontroller.get_planning_budget()))

    f.write("\n"+'*'*50)

    f.write("\n\n\n")
    f.write("\nHYPERPARAMTERS")
    f.write("\n"+'-'*5)
    f.write("\n")
    f.write("\nPROPERTY DETECTOR PARAMS\n\n")
    f.write(pprint.pformat(agent.PROPERTY_DETECTOR_PARAMS))
    f.write("\n\nMODEL LEARNER PARAMS\n\n")
    f.write(pprint.pformat(agent.MODEL_LEARNER_PARAMS))
    f.write("\n\nMETACONTROLER PARAMS\n\n")
    f.write(pprint.pformat(agent.METACONTROLLER_PARAMS))
    f.write("\n\nHEURISTIC PARAMS\n\n")
    f.write(pprint.pformat(agent.heuristic_params))
    f.write("\n\nHEURISTIC WEIGHTS\n\n")
    f.write(pprint.pformat(agent.heuristic_weights))

    f.close()
    filename = "{}_ts.{}_gb.{}_cb.{}_ab.{}.info".format(FLAGS.game_name, FLAGS.num_timesteps, FLAGS.generic_burn, FLAGS.class_burn, FLAGS.action_burn)
    f = open(outpath + filename, "w")
    f.write("empty")
    f.close()

    filename = "{}.tag".format(FLAGS.tag)
    f = open(outpath + filename, "w")
    f.write(FLAGS.tag)
    f.close()

    # Get current active branch
    repo = Repo('.')
    branch = repo.active_branch
    branch_name = branch.name
    commit = repo.head.commit

    filename = "git.txt"
    f = open(outpath + filename, "w")
    f.write("Branch: {}\n".format(branch_name))
    f.write("Last commit: {}".format(commit))
    f.close()


def load_custom_theories():
    """Bootstrap a theory to EMPA.

    The interpretation of this strategy is that we have played the game
    for X steps and lost. We are playing the game again using the theory
    built in the last episode.
    """
    if FLAGS.game_name == "Carnival":
        num_timesteps=150
        class_burn=25
    elif FLAGS.game_name == "SpaceInvaders":
        num_timesteps=225
        class_burn=25
    elif FLAGS.game_name == "Breakout":
        num_timesteps=500
        class_burn=25
    else:
        # probably return a blank theory
        # We don't have a hard coded theory for this game yet.
        raise NotImplementedError

    inference_dir = 'inference/tmp/{}'.format(FLAGS.game_name)
    game_timesteps_burn = "{}_{}_{}".format(FLAGS.game_name, num_timesteps, class_burn) # HACK(JP): starting off with a theory.
    learned_model_file = "/learned_models/game_desc_{}.p".format(game_timesteps_burn)
    game_desc = pickle.load(open(inference_dir + learned_model_file, 'r'))
    theory = Theory(base_desc_filename="examples/blank/blank.vgdl")
    enhance_game_description(game_desc)
    theory.game_desc = game_desc
    theory._scene = None  # Required to re-initialization of scene.
    theories = {'best': theory }
    return theories


def enhance_game_description(game_desc):
    correct_theory = Theory(
        base_desc_filename="inference/tmp/{}/custom_theories/{}.vgdl".format(
            FLAGS.game_name,
            FLAGS.game_name,
        )
    )
    for r in correct_theory.game_desc["descriptions"]["rules"]:
        for cond in r["conditions"]:
            new_params = [stringify(c) for c in cond["params"]]
            cond["params"] = new_params
        for effect in r["effects"]:
            new_params = [stringify(c) for c in effect["params"]]
            effect["params"] = new_params

    join_game_descriptions(game_desc, correct_theory.game_desc)


def toKey(num):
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


def stringify(x):
    try:
        return str(int(x))
    except:
        return str(x)


def dump_theory(theory, timestep, n=50):
    """Dump best theory every n frames.
    """
    if timestep % n != 0:
        return

    outpath = "experiments/{}/{}/{}/{}/game_descriptions/".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)

    if not os.path.exists(outpath):
        os.makedirs(outpath)

    filename = "{}_{}_{}_step-{}.json".format(
        FLAGS.game_name,
        FLAGS.num_timesteps,
        FLAGS.class_burn,
        timestep,
    )

    with open(outpath + filename,"wb") as fp:
        json.dump(theory.game_desc, fp)



# Consistency
# -----

def rebuild_plan_frame_by_frame(plan, scene, action_limit, hold_limit, timestep):
    """Make a movie frame by frame of a state action history.
        Args:
            plan (list): list of steps of plan.
            scene (obj): game simulator.
            ACTION_LIMIT (int): Max number of actions that an agent can take.
            discrete_game (bool): True for discrete games. False otherwise.
        """
    imagined_states = []
    for elem in plan:
        _imagined_state = scene.frame_simulate(
            state=elem["parent_state"],
            action=elem["action"],
            action_limit=action_limit,
            hold_action=elem["state"]["hold_action"],
            hold_limit=hold_limit,
            record=FLAGS.make_movie,
            name=[FLAGS.game_name],
        )
        imagined_states += _imagined_state
    movie_states = deepcopy(imagined_states)
    return movie_states