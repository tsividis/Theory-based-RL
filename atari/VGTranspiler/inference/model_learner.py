"""
HOW RULE LEARNING WORKS
=======================
    Rule learning is run at every 30th timestep T on all states until T. Before each run,
    a new model learner is created, internal dictionaries are reset (reset_internals) and the latest dictionaries
    are copied (copy_timesteps_to_dictionary), after which rule learning is instantiated (learn_theory):

    calculate_likelihoods - For each effect detected in the SAH, a range of 4 steps is considered to account
    for imprecise detection. Then, for each condition, rule locality constraint is applied with current effect
    following which P(E|C) is computed. This value is stored in a global dict and candidate rules are stored as (cond, eff, eff_range).

    rank_rules - Scores for candidate rules are computed as P(E|C) * 0.8 * 0.9 ^ eff_range, and stored.

    explain_effects - rules with score above 0.1 are shortlisted as candidates. Then, for each effect in the effects set,
    candidates for that effect are considered and iterated through in order of decreasing score. At each step, number of explained
    timesteps for the effect are tracked. If a candidate explains at least 20% more timesteps than already explained, it is learned, else omit.

    Learned rules are integrated into the theory.
"""

from collections import defaultdict
import logging
import random
import copy

# Third party
from absl import flags

# Local
from hyperparameters import MODEL_LEARNER_PARAMS


class Rule:
    def __init__(
        self,
        condition,
        effect,
        timesteps_where_rule_should_apply=[],
        occurrence_rate=0.2,
    ):
        self.condition = condition
        self.conditions = [condition]
        self.effect = effect
        self.occurrence_rate = occurrence_rate
        self.timesteps_where_rule_should_apply = timesteps_where_rule_should_apply

    def get_associated_objects(self):
        """
        Used in step_gui to get the associated IDs and classes in the rule.
        """
        object_ids = set()
        classes = set()

        # for condition in self.conditions:
        for param in self.condition.params:
            object_ids.add(param.id)
            classes.add(param.class_name)

        for param in self.effect.params:
            if hasattr(param, "id"):
                object_ids.add(param.id)
                classes.add(param.class_name)

        return object_ids, classes

    def __repr__(self):
        return str((self.condition, self.effect))

    def __hash__(self):
        return hash(tuple([hash(self.condition), hash(self.effect)]))

    def __eq__(self, other):
        return hash(self) == hash(other)

    def apply(self, state):
        """
        We use 'apply' when sampling rules in states. If state assertions are met
        in a given state, then a rule can be applied (meaning its effect 'occurs').
        """
        for condition in self.conditions:
            if condition.assertion_about_state:
                for assertion, val in condition.assertion_about_state.items():
                    if state.assertions_about_state[assertion] != val:
                        return None

        if self.occurrence_rate > random.random():
            return self

        return None


class ModelLearner(object):
    """Object that orchestrates the learning of Model that describes the world in terms
    of a ruleset.
    """

    def __init__(self):
        """Initialize the model learner."""

        # Parameters
        params = MODEL_LEARNER_PARAMS[flags.FLAGS.model_learner_params_idx]
        self.effect_range = params["EFFECT_OCCURRENCE_RANGE"]
        self.max_grouping_length = params["max_grouping_length"]
        self.max_grouping_distance = params["max_grouping_distance"]
        self.range_prior = params["range_prior"]
        self.prior_weight = params["prior_weight"]
        self.minimum_rule_score = params["minimum_rule_score"]
        self.added_explanation_threshold = params["added_explanation_threshold"]

        # Unique events
        self.effects = []
        self.conditions = []

        # Events in a given timestep
        self.timestep_conditions = defaultdict(set)
        self.timestep_effects = defaultdict(set)

        # Timesteps of a given event
        self.condition_timesteps = defaultdict(set)
        self.effect_timesteps = defaultdict(set)

        # Groupings
        self.condition_groupings = {}

        # Likelihoods
        self.cond_intersect_pct = defaultdict(lambda: 0)
        self.effect_intersect_pct = defaultdict(lambda: 0)

        # Rule stuff
        self.effect_to_explanations = defaultdict(set)
        self.scored_explanations = []
        self.filtered_composite_rank = defaultdict(lambda: 0)
        self.sorted_filtered_composite_rank = []
        self.learned_rules = []

    # ------------------------------------------
    #                G E T S
    # ------------------------------------------

    def get_learned_rules(self):
        return self.learned_rules

    def get_learned_rules_in_vgdl(self):
        return [self.__convert_rule_to_vgdl_format(rule) for rule in self.learned_rules]

    def get_filtered_composite_rank(self):
        return self.filtered_composite_rank

    def get_scored_explanations(self):
        return self.scored_explanations

    # ------------------------------------------
    #  V G D L  &  R U L E  F O R M A T T I N G
    # ------------------------------------------

    def __convert_rule_to_vgdl_format(self, rule):
        """Converts a rule to a VGDL format.

        Parameters
        ----------
        rule : Rule
            Rule to be converted.

        Returns
        -------
        newrule : dict
            VGDL format of the rule.
        """
        new_conditions = []

        for condition in rule.conditions:
            formatted_condition_params = [
                p.class_name if p.__class__.__name__ == "ObjectClass" else p
                for p in condition.params
            ]
            new_condition = {
                "name": condition.name,
                "params": formatted_condition_params,
            }
            new_conditions.append(new_condition)

        formatted_effect_params = [
            p.class_name if p.__class__.__name__ == "ObjectClass" else p
            for p in rule.effect.params
        ]
        new_effect = {"name": rule.effect.name, "params": formatted_effect_params}

        newrule = {
            "conditions": new_conditions,
            "effects": [new_effect],
            "flag": 1,  # NOTE(P): what is this flag?
            "selector": None,  # NOTE(JP): what is this selector?
        }

        return newrule

    def convert_explanation_to_rule_object(self, explanation):
        condition, effect, effect_range = explanation
        timesteps_where_rule_should_apply = sorted(
            list(self.condition_timesteps[condition])
        )
        return Rule(condition, effect, timesteps_where_rule_should_apply)

    def convert_explanations_to_rules(self):
        rules = set()
        for effect, explanations in self.effect_to_explanations.items():
            for explanation in explanations:
                rules.add(self.convert_explanation_to_rule_object(explanation))

        self.learned_rules = rules

    # ------------------------------------------
    #     E V E N T   F O R M A T T I N G
    # ------------------------------------------

    def set_detected_events(self, detected_conditions, detected_effects):
        """Add detected events (conditions and effects) to the model learner.

        Args:
            detected_conditions (list): list of detected conditions.
            detected_effects (list): list of detected effects.
        """

        timesteps = max(detected_conditions.keys())
        for timestep in range(timesteps):
            effects = detected_effects[timestep]
            conditions = detected_conditions[timestep]

            for effect in effects:
                # Adds the effect to a unique list of effects
                unique_effect = self.__add_to_events(self.effects, effect)

                # Adds the objects of current effect to the unique effect
                # (This is necesary to run rule_locality)
                objects = unique_effect.all_timestep_objects.__or__(set(effect.objects))
                unique_effect.all_timestep_objects = objects

                # Update timesteps->effect and effect->timesteps
                self.effect_timesteps[unique_effect].add(timestep)
                self.timestep_effects[timestep].add(unique_effect)

            for condition in conditions:
                # Adds the condition to a unique list of condition
                unique_condition = self.__add_to_events(self.conditions, condition)

                # Update timesteps->condition and condition->timesteps
                self.condition_timesteps[unique_condition].add(timestep)
                self.timestep_conditions[timestep].add(unique_condition)

        self.__compute_condition_groupings()

    def __add_to_events(self, events, event):
        """Adds an event to the (unique) events list and returns the unique event
        that corresponds to the event given.

        Parameters
        ----------
        events : list
            list with (unique) events.
        event : Event
            Event to beadded
        Returns
        -------
        int
            position of the event in the canonical events list.
        """
        for unique_event in events:
            if event.same_event(unique_event):
                return unique_event

        new_event = copy.deepcopy(event)
        events.append(new_event)
        return new_event

    def __compute_condition_groupings(self):
        """Condition groupings are a way to adress issues with rule learning. In particular with
        conditions that are observed continually but for the eye of a human would represent only
        one event, an example is the following:

        When the ball of pong hits the palette we observe (in the state action history)
        between 4 and 7 collisions. That's not what's happening in reality, there's only
        one collision but it takes seven timesteps to ocurr.

        Why is this relevant? Because in rule learning we will use:
            count(condition_was_observed) / count(both_condition_and_effect_were_observed)
        to compute the likelihood of effect following condition.

        There are several cases where the condition is observed in many continuous timesteps
        (lets say 7) but the effect (a reward or a loss of life) is observed only once.
        As a consequence rule learning would give that likelihood a score of 1/7 when
        in reality it should be 1/1.

        With groupings we collapse this groups of continuos observations into one limiting
        with a max grouping size.
        """

        max_grouping_length = self.max_grouping_length
        max_grouping_distance = self.max_grouping_distance

        for condition in self.condition_timesteps:
            timesteps = sorted(self.condition_timesteps[condition], reverse=False)
            self.condition_groupings[condition] = {}

            current_grouping = 0
            number_of_continous_observations = 0
            last_timestep = timesteps[0]

            for timestep in timesteps:

                # There's a big gap so we have to create a new grouping
                violate_continuity = (
                    abs(timestep - last_timestep) > max_grouping_distance
                )

                # The grouping is to long  so we have to create a new grouping
                to_long_grouping = (
                    number_of_continous_observations > max_grouping_length
                )

                if violate_continuity or to_long_grouping:
                    number_of_continous_observations = 0
                    current_grouping += 1
                else:
                    number_of_continous_observations += 1

                self.condition_groupings[condition][timestep] = current_grouping
                last_timestep = timestep

    # ------------------------------------------
    #    T H E O R Y   L E A R N I N G
    # ------------------------------------------

    def learn_theory(self):
        """Learn theory of the world."""
        self.calculate_likelihoods()
        self.rank_rules()
        self.explain_effects()
        self.convert_explanations_to_rules()

    def account_for_imprecise_detection(self, timesteps, n):
        """Returns a new set of timesteps where each observation is extended to n
        timesteps before and after

        Parameters
        ----------
        timesteps : list
            List of timesteps.

        Returns
        -------
        list
            List of new timesteps.
        """
        new_timesteps = []
        for timestep in timesteps:
            for t in range(0, n + 1):
                new_timesteps.append(timestep + t)
                new_timesteps.append(timestep - t)
        new_timesteps = set([t for t in new_timesteps if t >= 0])
        new_timesteps = new_timesteps.union(timesteps)
        return new_timesteps

    def extend_effect_range(self, effect):
        """Account for imprecise detection of effects adding a new set of timesteps
        in a vicinity of effect_range timesteps around effect.

        Parameters
        ----------
        effect : Effect
            Effect to be accounted for.

        Returns
        -------
        list
            A list containing tuples with (effect, new_timesteps, effect_range)
        """
        timesteps = self.effect_timesteps[effect]
        imprecise_detection = []

        for n in range(0, self.effect_range):
            new_timesteps = self.account_for_imprecise_detection(timesteps, n)
            imprecise_detection.append((effect, new_timesteps, n))

        return imprecise_detection

    def prob_effect_given_condition(self, condition, effect_timesteps):
        """In this function P(E | C) = P(E and C)/P(C) is computes as |E intersect C| / |E| where:
            - |E intersect C| is the number of condition groupings where the effect
              was observed at some timestep of the grouping.
            - |C| is the number of condition groupings we've got.

            This computation is used in rank_rules as the probability of P(E | C)

        Parameters
        ----------
        condition : rules_theory.Condition_Repr
            The condition representation we're using to explain a given effect.
        effect_timesteps : list
            List with the timesteps in which given effect was observed

        Returns
        -------
        float
            An estimation of  P(E | C) = P(E and C) / P(C)
        """
        condition_grouping = self.condition_groupings[condition]

        # Get the number of groupings where the condition was observed
        number_of_groupings = len(set(condition_grouping.values()))

        # Get the number of groupings where the effect was observed
        matched_groupings = set()
        for effect_timestep in effect_timesteps:
            if effect_timestep in condition_grouping:
                grouping = condition_grouping[effect_timestep]
                matched_groupings.add(grouping)

        return float(len(matched_groupings)) / number_of_groupings

    def calculate_likelihoods(self):
        """Computes p(E|C) and P(C|E)

        P(E|C) is computed by the function `prob_event_given_condition_groupings`
        using the grouping idea (for more about) them check out
        `compute_condition_groupings`.

        P(C|E) is computed but not used as it is. A computation of P(C|E) is used to
        calculate the explained percentage of an effect given a set of conditions.
        For more check out `get_explained_pct`
        """

        # Accounting for imprecise detection
        imprecise_detection = []
        for effect in self.effects:
            imprecise_detection.extend(self.extend_effect_range(effect))

        for effect, effect_timesteps, effect_range in imprecise_detection:
            for condition in self.conditions:

                # Verifying rule locality for kill effects
                rule_locality = condition.check_for_locality(effect)
                loss_of_life_or_reward = (
                    effect.name == "LossOfLife" or effect.name == "Reward"
                )
                if (not rule_locality) and (not loss_of_life_or_reward):
                    continue

                proposed_rule = (condition, effect, effect_range)
                condition_timesteps = self.condition_timesteps[condition]
                mutual_timesteps = condition_timesteps.intersection(effect_timesteps)

                # calculates (|E intersect C| / |C|)
                if len(condition_timesteps) > 0:
                    prob = self.prob_effect_given_condition(condition, effect_timesteps)
                    self.cond_intersect_pct[proposed_rule] = prob

                # calculates (|E intersect C| / |E|)
                if len(effect_timesteps) > 0:
                    prob = float(len(mutual_timesteps)) / len(effect_timesteps)
                    self.effect_intersect_pct[proposed_rule] = prob

    def rank_rules(self):
        """
        Rank rules by a combination of 'likelihood' and 'prior' where:
            - `likelihood` is P(E|C)
            - `prior` accounts for the range between observing the condition and the
            effect in the following way 0.9 ^ eff_range
        """

        for rule, likelihood in self.cond_intersect_pct.items():

            condition, effect, effect_range = rule

            # Prior calculation
            prior = self.range_prior ** effect_range

            # Likelihood * prior
            recall = self.effect_intersect_pct[rule]
            self.filtered_composite_rank[rule] = (likelihood * prior, recall * prior)


        self.sorted_filtered_composite_rank = sorted(
            [rule for rule in self.filtered_composite_rank.items()],
            key=lambda rule: rule[1],
            reverse=True,
        )

    def explain_effects(self):
        """
        Rank rules by a combination of 'likelihood' and 'prior'.

        TODO: Remove the criteria where we pick rules above the threshold
        """

        # Pick rules above threshold
        ruleset = [
            (rule, score)
            for rule, (score,recall) in self.sorted_filtered_composite_rank
            if score > self.minimum_rule_score
        ]

        for effect in self.effects:
            # Pick all rules from ord rank corresponding to this effec
            candidates = [(rule, score) for rule, score in ruleset if effect == rule[1]]

            # Explain effect
            self.provide_explanations_until_threshold(effect, candidates)

        self.scored_explanations = sorted(
            self.scored_explanations, key=lambda x: x[1], reverse=True
        )

    def provide_explanations_until_threshold(self, effect, candidates):
        """
        Keep (greedily) adding explanations until we're explaining the desired
        effect well enough.
        """

        def added_explanation(explained_pct, new_explained_pct):
            percentage_difference = new_explained_pct - explained_pct
            if explained_pct == 0:
                return 1
            else:
                return percentage_difference / explained_pct

        best_candidates, explained_pct = [], 0.0

        for candidate, score in candidates:

            # Completely explained the effect
            if explained_pct == 1.0:
                break

            # Trying to explain the effect with new candidate
            candidates_to_explain = best_candidates + [candidate]
            new_explained_pct = self.get_explained_pct(effect, candidates_to_explain)
            explanation_added = added_explanation(explained_pct, new_explained_pct)

            if explanation_added > self.added_explanation_threshold:

                # Update candidates and current explained percentage
                best_candidates = candidates_to_explain
                explained_pct = new_explained_pct

                # Update effect explanations
                self.effect_to_explanations[effect].add(candidate)
                self.scored_explanations.append((candidate, score))

    def get_explained_pct(self, effect, candidates):
        """
        Given a set of candidate conditions C = {C1, ..., Cn} we'll compute:

            P({C1, ..., Cn} | E) = P(C|E)
                                 = |E intersect C| / |E|

        We'll use that probability to tell how much of the given effect is explained
        by the set of conditions given.
        """
        # Timesteps where the effect was observed
        timesteps_to_explain = self.effect_timesteps[effect]
        if len(timesteps_to_explain) == 0:
            return 1.0

        # Given a set of candidate explanations, how many of the timesteps
        # are explained?
        timestemps_with_explanation = set()
        for condition, effect, effect_range in candidates:
            timestemps_with_explanation = timestemps_with_explanation.union(
                self.account_for_imprecise_detection(
                    self.condition_timesteps[condition], effect_range
                )
            )

        # How many timesteps where the effect was observed are explained by at least
        # one candidate
        explained_timesteps = timestemps_with_explanation.intersection(timesteps_to_explain)
        return min(1.0, 1.0 * len(explained_timesteps) / len(timesteps_to_explain))

    # ------------------------------------------
    #             L O G G I N G
    # ------------------------------------------

    def log_top_rules_ranked(self, top_n=100):

        ruleset = self.filtered_composite_rank
        ordered_ruleset = sorted(
            [rule for rule in ruleset.keys()],
            key=lambda rule: ruleset[rule],
            reverse=True,
        )

        logging.info("========================================")
        logging.info(
            "RULE RANKING BEFORE EXPLANATION PRUNING: ({} rules)".format(len(ruleset))
        )
        logging.info("========================================")
        for rule in ordered_ruleset[:top_n]:
            logging.info("{} - {}".format(rule, ruleset[rule]))

        logging.info("========================================")
        logging.info("RULE RANKING: ({} rules)".format(len(self.scored_explanations)))
        logging.info("========================================")
        for rule, score in self.scored_explanations[:top_n]:
            logging.info("{} - {}".format(rule, score))

    # ------------------------------------------
    #            I N G E S T I O N
    # ------------------------------------------

    def ingest(self, detected_conditions, detected_effects):
        """Run sequential inference on a full trace (complete sah).

        Parameters
        ----------
        detected_conditions : list
            detected conditions by property detector
        detected_events : [type]
            detected events by property detector

        Returns
        -------
        """
        # Setting detected events
        self.set_detected_events(detected_conditions, detected_effects)

        # Learning theory
        self.learn_theory()

        # Logging top rules
        self.log_top_rules_ranked()
