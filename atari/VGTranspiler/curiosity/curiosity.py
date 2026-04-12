"""
curiosity.py
-----
A class that models curiosity for EMPA.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict, Counter
from itertools import combinations_with_replacement

# Third party
from absl import app
from absl import flags
from absl import logging
from IPython import embed

# Local
from game_description_analysis import destructible_classes, destructible_by_us_classes
from helpers import Helpers as _Helpers
HELPERS = _Helpers()
from planning.heuristics.heuristic_constants import INTERACTION_TYPES


#####################
#                   #
#     Constants     #
#                   #
#####################

CLASS_PAIR_COUNT_THRESHOLD = 1
HYPOTHESIS_SPACE_FOR_CLASS_COUNTS = [0]


#####################
#                   #
#     Curiosity     #
#                   #
#####################

class Curiosity(object):
    """
    A class that models curiosity for EMPA. Curiosity consists of two main components,
    curiosity subgoals and curiosity goal gradients. This class contains data structures
    that are required to operate the two curiosity components.

        curiosity_subgoal: Identify states where curiosity goals are met.
        curiosity_goal_gradient: A component that value for states according to positive
            and negative reward associated with object classes and distance between the
            player and the objects.

    Attributes:
        collision_counts(defaultdict): keeps track of the number of collisions observed
            for all pair combinations of classes.
        class_pairs_of_interest(list): contains pairs of classes that we are interested
            in seeing them make contact.
        destructible_class_counts(defaultdict: contains a set for each class that has
            the number of observered counts at different points of the game. We use it
            to generate/falsify termination hypotheses.
        destructible_classes_and_pairs_that_destroy(dict): for each class there is a
            list of the classes it destroys.
        hypothesized_terminations(list): contains a list of tuples that represent
            hypothesized termination confitions.
        hypothesized_termination_associated_goal_gradient_classes(list): TODO
    """

    def __init__(self, theories):
        self.theories = theories
        self.collision_counts = defaultdict(lambda: 0)
        ## keep track of what counts of each class we've seen, so we can generate/falsify termination hypotheses
        self.destructible_class_counts = defaultdict(lambda:set())
        self.class_pairs_of_interest = []
        self.destructible_classes_and_pairs_that_destroy = {}
        self.hypothesized_terminations = []
        self.hypothesized_termination_associated_goal_gradient_classes = []
        self.falsified_hypothesized_terminations = set()
        self.collision_count_processed_timesteps = set()
        self.agent_class = None
        self.discarded_curiosity_pairs = set()
        self.classes_of_interest = set()

        self.initialize_collision_counts()
        self.initialize_termination_curiosity()

        self.unknown_effects_of_interest = set()
        self.unknown_effects_to_avoid = set()
        self.unknown_effects = defaultdict(lambda: set())





    def update(self, theories, state, detected_conditions, object_classes):
        """Update curiosity internal properties.

        Properties are being cleared and updated retroactively: collision counts,
        curiosity pairs, destructible counts and termination hypothesis.
        """
        self.update_theories(theories)
        self.update_classes_of_interest(object_classes)
        self.initialize_collision_counts()
        self.update_collision_counts(state, detected_conditions)
        self.update_curiosity_pairs()

        self.initialize_termination_curiosity()
        self.update_destructible_counts(state)
        self.update_termination_hypotheses()
        self.agent_class = object_classes['agent_class'] if 'agent_class' in object_classes else None
        self.update_unknown_effects(state)

    def update_theories(self, theories):
        self.theories = theories
        self.best_theory = theories["best"]

    def update_classes_of_interest(self, object_classes):
        concepts_of_interest = ["agent_class", "bullet_class", "ball_class"]
        self.classes_of_interest = set()
        for concept_name, info in object_classes.iteritems():
            if concept_name == "agent_class":
                self.classes_of_interest.add(info)
            else:
                self.classes_of_interest.add(info[0])

    # Collision counts
    # ---

    def initialize_collision_counts(self):
        """Initialize untracked collision counts.
        """
        for theory in self.theories.values():
            class_tree = theory._game_desc['descriptions']['classes']
            classes = set(HELPERS.extract_base_classes_from_class_tree(class_tree))
            class_pairs = list(combinations_with_replacement(classes, 2))
            for class_pair in class_pairs:
                if self.collision_counts[tuple(sorted(class_pair))] <= 0:
                    self.collision_counts[tuple(sorted(class_pair))] = 0

    def update_collision_counts(self, state, detected_conditions):
        """Update collision counts using information from event detection.
        """
        available_timesteps = set(detected_conditions.keys())
        unprocessed_timesteps = available_timesteps - self.collision_count_processed_timesteps
        self.collision_count_processed_timesteps.update(unprocessed_timesteps)
        ground_truth_conditions = {k:v for k,v in detected_conditions.iteritems() if k in unprocessed_timesteps}

        for timestep, conditions in ground_truth_conditions.iteritems():
            for event_tuple in conditions:
                event_name, event_args = event_tuple.name, event_tuple.classes
                if event_name in INTERACTION_TYPES['Contact']:
                    class_pair = tuple(sorted((event_args[0], event_args[1])))
                    self.collision_counts[class_pair] += 1

    # Termination hypotheses
    # ---

    def initialize_termination_curiosity(self):
        """
        Narcissist mode: destructible_by_us_classes()
        ---
        we only posit termination hypothesis of things we can actually kill.
        """
        self.destructible_classes_and_pairs_that_destroy = {}
        for theory in self.theories.values():
            for item in destructible_by_us_classes(theory._game_desc, self.classes_of_interest):
                destructible_class, pairs_that_destroy = item[0], item[1]
                if destructible_class in self.destructible_classes_and_pairs_that_destroy:
                    self.destructible_classes_and_pairs_that_destroy[destructible_class].extend(pairs_that_destroy)
                else:
                    self.destructible_classes_and_pairs_that_destroy[destructible_class] = pairs_that_destroy

    def update_destructible_counts(self, state):
        for destructible_class in self.destructible_classes_and_pairs_that_destroy.keys():
            self.destructible_class_counts[destructible_class].add(HELPERS.count_instances_in_state(state, destructible_class))

    def update_termination_hypotheses(self):
        self.hypothesized_terminations = []
        self.hypothesized_termination_associated_goal_gradient_classes = []

        # kill everything that is not the agent.
        self.hyperaggresive_hypothesized_terminations = []
        self.hyperaggresive_hypothesized_termination_associated_goal_gradient_classes = []

        for destructible_class in self.destructible_classes_and_pairs_that_destroy.keys():
            observed_counts = self.destructible_class_counts[destructible_class]
            # NOTE(JP): We don't want to have termination conditions for agent bullet and ball.
            if destructible_class not in self.classes_of_interest:
                for hypothesized_number in HYPOTHESIS_SPACE_FOR_CLASS_COUNTS:
                    # NOTE(JP): Add hypperaggressive information.
                    self.hyperaggresive_hypothesized_terminations.append((destructible_class, hypothesized_number, 'eq'))
                    self.hyperaggresive_hypothesized_termination_associated_goal_gradient_classes.extend(self.destructible_classes_and_pairs_that_destroy[destructible_class])

                    if hypothesized_number not in observed_counts:
                        self.hypothesized_terminations.append((destructible_class, hypothesized_number, 'eq'))
                        self.hypothesized_termination_associated_goal_gradient_classes.extend(self.destructible_classes_and_pairs_that_destroy[destructible_class])
                    else:
                        self.falsified_hypothesized_terminations.add((destructible_class, hypothesized_number, 'eq'))
                        # print "observed {} for {}".format(hypothesized_number, destructible_class)
                        self.destructible_classes_and_pairs_that_destroy.pop(destructible_class) # stop tracking this class


    # Other


    def update_curiosity_pairs(self):
        """Update list of curiosity pairs of interest.

        (1) Discard curiosity pairs that we've seen collide.
        (2) Discard curiosity pairs that we've seen collide in the simulator but not
            in the actual game.
        (3) Discard curiosity pairs that don't include either: the agent, bullet or balls.
        """
        def curiosity_pair_includes_class_of_interest(class_pair):
            return class_pair[0] in self.classes_of_interest or class_pair[1] in self.classes_of_interest

        self.class_pairs_of_interest = []
        for class_pair, count in self.collision_counts.items():
            if count >= CLASS_PAIR_COUNT_THRESHOLD:
                continue
            elif class_pair in self.discarded_curiosity_pairs:
                continue
            # NOTE(JP): We only care about curiosity subgoals of objects of interest.
            elif not curiosity_pair_includes_class_of_interest(class_pair):
                continue
            else:
                self.class_pairs_of_interest.append(class_pair)

        # logging.debug("discarded_curiosity_pairs")
        # logging.debug(self.discarded_curiosity_pairs)
        # logging.debug("class_pairs_of_interest")
        # logging.debug(self.class_pairs_of_interest)

    def add_discarded_curiosity_pair(self, pair):
        self.discarded_curiosity_pairs.add(pair)

    # Unknown effect
    # ---

    def update_unknown_effects(self, state):
        for effects in state["detected_effects"]:
            for effect in effects:
                if effect[0] == "Unknown":
                    logging.debug("DEBUG")
                    logging.debug(effect)
                    pair = effect[1]
                    self.counter_unknown_effects[pair] += 1

    def update_unknown_effects_of_interest(self, effect):
        classes = [param.class_name for param in effect.params]
        effect_tuple = tuple([effect.effect, tuple(classes)])
        self.unknown_effects_of_interest.add(effect_tuple)

    def update_unknown_effects_to_avoid(self, effect):
        classes = [param.class_name for param in effect.params]
        effect_tuple = tuple([effect.effect, tuple(classes)])
        self.unknown_effects_of_interest.discard(effect_tuple)
        self.unknown_effects_to_avoid.add(effect_tuple)

    def update_unknown_effects_record(self, state_action_history):
        WINDOW = 30

        for state, action in state_action_history[-WINDOW:]:
            for effect in state["detected_effects"]:
                    if effect.effect == "Unknown":
                        self.unknown_effects[state["timestep"]].add(effect)

        MAX_UNKNOWN_EFFECTS_OBSERVED = 0
        self.counter_unknown_effects = Counter()
        for timestep, effects in self.unknown_effects.iteritems():
            for effect in effects:
                self.counter_unknown_effects[effect] += 1
                if self.counter_unknown_effects[effect] > MAX_UNKNOWN_EFFECTS_OBSERVED:
                    self.update_unknown_effects_to_avoid(effect)
                else:
                    self.update_unknown_effects_of_interest(effect)
