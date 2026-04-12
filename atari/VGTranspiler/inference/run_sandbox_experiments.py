"""
run_sanbox_experiments.py
-----

Status summary:
Right now this is behaving reasonably. Given an expected failure rate,
it tries to explain events that exceed that failure rate.
As a result, this will sometimes provide more or fewer explanations than necessary
and will not always find the correct ruleset.

Additional tuning can be done, but it might be worth, at this point, thinking more
about how to shape the planner policy so that it generates interactions that are under
its control, rather than tuning this more.

TODO: Add a locality bias. For things that are happening in the same timestep,
the prior should heavily favor cases where the objects on the Effect side
are also on the Condition side.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard Library
import os

# Third Party
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Local
from model_learner import *
from detection_inference.rules_theory import Effect_Repr, Condition_Repr
from detection_inference.util import ObjectClass
from detection_engine import conduct_inference, run_inference, run_inference_on_pickle

## expose rule occurrence parameter, too.

#######################
#					  #
#	   EXPERIMENT     #
#					  #
#######################
dirname = './inference/plots/sanbdox_plots/'
if not os.path.isdir(dirname):
	os.makedirs(dirname)


aa_kill_a = Rule(conditions=[Condition('Collision', ('a', 'a'))], effect=Effect('Kill_a'))

ab_kill_a = Rule(conditions=[Condition('Collision', ('a', 'b'))], effect=Effect('Kill_a'))

ab_bounce = Rule(conditions=[Condition('Collision', ('a', 'b'))], effect=Effect('BounceForward'))

abp_kill_a = Rule(conditions=[Condition('Collision', ('a','b')), Condition(assertion_about_state={'avatar_state':0})], effect=Effect('Kill_a'))

abp_kill_b = Rule(conditions=[Condition('Collision', ('a','b')), Condition(assertion_about_state={'avatar_state':0})], effect=Effect('Kill_b'))

ab_win = Rule(conditions=[Condition('Collision', ('a', 'b'))], effect=Effect('Win'))

abp_win = Rule(conditions=[Condition('Collision', ('a','b')), Condition(assertion_about_state={'avatar_state':0})], effect=Effect('win'))

abp_stepBack = Rule(conditions=[Condition('Collision', ('a','b')), Condition(assertion_about_state={'avatar_state':1})], effect=Effect('StepBack'))

ac_lose = Rule(conditions=[Condition('Collision', ('a', 'c'))], effect=Effect('Lose'))

ac_kill_a = Rule(conditions=[Condition('Collision', ('a', 'c'))], effect=Effect('Kill_a'))

ac_kill_c = Rule(conditions=[Condition('Collision', ('a', 'c'))], effect=Effect('Kill_c'))

ad_lose = Rule(conditions=[Condition('Collision', ('a', 'd'))], effect=Effect('Lose'))

ad_kill_a = Rule(conditions=[Condition('Collision', ('a', 'd'))], effect=Effect('kill_a'))

ae_kill_a = Rule(conditions=[Condition('Collision', ('a', 'e'))], effect=Effect('kill_a'))

ae_cor = Rule(conditions=[Condition('Collision', ('a', 'e'))], effect=Effect('ChangeOrientationRelative'))

af_pickUp = Rule(conditions=[Condition('Collision', ('a', 'f'))], effect=Effect('PickUp'))

af_pull = Rule(conditions=[Condition('Collision', ('a', 'f'))], effect=Effect('PullWith'))

ab_cor = Rule(conditions=[Condition('Collision', ('a', 'b'))], effect=Effect('ChangeOrientationRelative'))

bc_kill_b = Rule(conditions=[Condition('Collision', ('b', 'c'))], effect=Effect('Kill_b'))

bc_bounceforward = Rule(conditions=[Condition('Collision', ('b', 'c'))], effect=Effect('BounceForward'))

bd_kill_b = Rule(conditions=[Condition('Collision', ('b', 'd'))], effect=Effect('Kill_b'))

be_kill_b = Rule(conditions=[Condition('Collision', ('b', 'e'))], effect=Effect('Kill_b'))

cd_kill_c = Rule(conditions=[Condition('Collision', ('c', 'd'))], effect=Effect('Kill_c'))

ce_hteleport = Rule(conditions=[Condition('Collision', ('c', 'e'))], effect=Effect('HorizontalTeleport'))

de_hteleport = Rule(conditions=[Condition('Collision', ('d', 'e'))], effect=Effect('HorizontalTeleport'))

de_kill_e = ed_bounceforward = Rule(conditions=[Condition('Collision', ('d', 'e'))], effect=Effect('kill_e'))

ed_bounceforward = Rule(conditions=[Condition('Collision', ('e', 'd'))], effect=Effect('BounceForward'))

fd_co = Rule(conditions=[Condition('Collision', ('f', 'd'))], effect=Effect('ChangeOrientation'))

fe_hteleport= Rule(conditions=[Condition('Collision', ('f', 'e'))], effect=Effect('HorizontalTeleport'))



rulesets = {#'set1': {aa_kill_a, ab_kill_a, ab_killa, abp_stepBack, ac_kill_a},
			#'set2': {ab_kill_a, abp_stepBack},
			'assemblyline': {ac_kill_a, bc_kill_b, bd_kill_b, be_kill_b, ad_kill_a, cd_kill_c, fd_co, ae_cor, ab_cor},
			'breakout': {ab_bounce, bc_kill_b, ed_bounceforward},
			# 'zelda': {abp_kill_b, abp_win, ab_kill_a, bd_kill_b, ac_kill_a, cd_kill_c, ae_kill_a, de_kill_e, af_pickUp},
			# 'frogger': {ab_win, ac_kill_a, ac_lose, ad_kill_a, ad_lose, ce_hteleport, de_hteleport, fe_hteleport, af_pull}
			# 'cause_overlap': {ac_kill_a, ab_kill_a, bc_kill_b, bc_bounceforward}
			}

parameters = {
	'timesteps_explained_by_combination_of_rules_threshold' : .8,
	'set_overlap_cutoff': .7,
	'condition_false_negative_rates': 0.,
	'condition_false_positive_rates': 0.,
	'effect_false_negative_rates': 0.2,
	'effect_false_positive_rates': 0.0
}


condition_false_negative_ranges = np.array(range(0,3,1))/10.
condition_false_positive_ranges = np.array(range(0,3,1))/10.
effect_false_negative_ranges = np.array(range(0,3,1))/10.
effect_false_positive_ranges = np.array(range(0,3,1))/10.


def search_parameter_space():
	## Searches parameter grid defined above, on all games/rulesets defined in
	## rulesets dict. Produces "learning-curve" plots.

	data = []
	model_dict = defaultdict(lambda: [])
	for params in itertools.product(*[condition_false_negative_ranges, condition_false_positive_ranges, effect_false_negative_ranges, effect_false_positive_ranges]):


		parameters['condition_false_negative_rates'] = params[0]
		parameters['condition_false_positive_rates'] = params[1]
		parameters['effect_false_negative_rates'] = params[2]
		parameters['effect_false_positive_rates'] = params[3]

		condition_vals = str('cfn: {}, cfp: {}'.format(params[0], params[1]))
		effect_vals = str('efn: {}, efp: {}'.format(params[2], params[3]))
		param_name = condition_vals + ' ' + effect_vals
		print param_name

		for ruleset_name,ruleset in rulesets.items():
			for i, steps in enumerate(range(0,500,20)):
				score, events, models = run_experiments(ruleset, steps, parameters, 10)
				data.append((ruleset_name, param_name, condition_vals, effect_vals, steps, score, events))
				model_dict[param_name].append((score, events, models))

	generate_plots(data)


# score, models = run_experiments(rules, 500, parameters, 10)

def generate_plots(data):
	df = pd.DataFrame(data,
				   columns =['Ruleset', 'Param_name', 'Condition_vals', 'Effect_vals', 'Timesteps', 'Score', 'Events'])

	filled_markers = ('o', 'v', '^', '<', '>', '8', 's', 'p', '*', 'h', 'H', 'D', 'd', 'P', 'X')

	sns.set_style("white")

	for effect_val in df.Effect_vals.unique():
		effect_val_subset = df[df['Effect_vals']==effect_val]
		for ruleset_name in effect_val_subset.Ruleset.unique():
			subset = effect_val_subset[effect_val_subset['Ruleset']==ruleset_name]
			f, ax = plt.subplots(figsize=(8, 6))
			ax.set(ylim=(0, 1))
			ax.set_title('{}, {}'.format(ruleset_name, effect_val))

			sns.despine(f, left=True, bottom=True)

			sns.lineplot(x="Events", y="Score",
							hue="Condition_vals", #size="depth",
							palette="ch:r=-.2,d=.3_r",
							data=subset, ax=ax)

			## If you want to plot against timesteps
			# ax2 = ax.twinx()
			# df.plot(x="Timesteps", y="Events", ax=ax2, legend=False)

			# sns.lineplot(x="Timesteps", y="Score",
			#                 hue="Condition_vals", #size="depth",
			#                 palette="ch:r=-.2,d=.3_r",
			#                 data=subset, ax=ax)
			# ax2 = ax.twinx()
			# df.plot(x="Timesteps", y="Events", ax=ax2, legend=False)


			lgd = plt.legend(loc='upper center',bbox_to_anchor=(.5, -.2), borderaxespad=0.)

			plt.savefig(dirname+'ruleset: {}'.format(ruleset_name) + 'effect_vals: {}.png'.format(effect_val),bbox_extra_artists=(lgd,),bbox_inches='tight', dpi=500)


"""
How to run
-----
We can run three different variations.

	1. Run a test on a state action history.
		>>> python -m inference.run_sandbox_experiments --sah experiments/dodge/2020.02.25_11.08.06_vgdl2_experiment/state_action_history.p

	2. Run a sanbox test.
		>>> python -m inference.run_sandbox_experiments --sandbox=True

	3. Run a formatted sanbox test.
		>>> python -m inference.run_sandbox_experiments --formatted_sandbox=True
"""

if __name__ == '__main__':
	import argparse
	import pickle
	import random

	def str2bool(v):
		if v.lower() in ('yes', 'true', 't', 'y', '1'):
			return True
		elif v.lower() in ('no', 'false', 'f', 'n', '0'):
			return False
		else:
			raise argparse.ArgumentTypeError('Boolean value expected.')

	# random.seed(12345)

	parser = argparse.ArgumentParser(description="Interpret from existing pkl file.")
	parser.add_argument('--sah_pickle', type=str, default=str(0), help='pickled state action history file')
	parser.add_argument('--sandbox', type=str2bool, default=False, help='flag for whether to run sandbox experiment')
	parser.add_argument('--formatted_sandbox', type=str2bool, default=False, help='flag for whether to run formatted sandbox experiment')
	args = parser.parse_args()

	logging.info("Args: {}".format(args))

	if args.sah_pickle != '0':

		##e.g.,  python -m inference.run_sandbox_experiments --sah experiments/dodge/2020.02.25_11.08.06_vgdl2_experiment/state_action_history.p

		# load the pickled state action history and directly conduct inference
		state_action_history = pickle.load( open( args.sah_pickle, "rb" ) )
		score, model = run_inference(parameters=parameters, state_action_history=state_action_history)

		# Code for testing detection of far off events:
		# from time import time
		# game= "Pong"
		# from random import shuffle
        #
		# dummy_object = ObjectClass({"class_name": "a", "id": 1})
		# test_rule = "((DummyCondition: ['a', 'a'],), DummyEffect: ['a'])"
		# num_iters = 20
		# effect_range = 10
		# num_inserts = 3
		# outer_results = []
		# inner_results = []
        #
		# start = time()
		# for i in range(num_iters):
		# 	state_action_history = pickle.load(open("data/{}_sah.pickle".format(game), "rb"))
        #
		# 	num_steps = len(state_action_history["state_action_history"])
		# 	insertion_points = range(num_steps)
		# 	shuffle(insertion_points)
        #
        #
		# 	for insertion in insertion_points[:num_inserts]:
		# 		state_action_history["detected_conditions"][insertion].append(
		# 			Condition_Repr("DummyCondition", (dummy_object, dummy_object))
		# 		)
		# 		effect_insert_points = set()
		# 		if insertion - effect_range >= 0:
		# 			effect_insert_points.add(insertion-effect_range)
		# 		if insertion + effect_range < num_steps:
		# 			effect_insert_points.add(insertion+effect_range)
		# 		if len(effect_insert_points) == 0:
		# 			raise Exception("Could not insert effect with condition at {} and range {} (num steps = {})".format(insertion, effect_range, num_steps))
		# 		effect_insert_points = list(effect_insert_points)
		# 		shuffle(effect_insert_points)
		# 		effect_insert = effect_insert_points[0]
		# 		state_action_history["detected_effects"][effect_insert].append(
		# 			Effect_Repr("DummyEffect", (dummy_object, ))
		# 		)
        #
		# 	score, model = run_inference_on_pickle(
		# 		parameters=parameters,
		# 		state_action_history=state_action_history,
		# 		effect_range=effect_range
		# 	)
		# 	inner_results.append((test_rule in [str(r) for r in model.learned_rules]))
		# end = time()
        #
		# outer_results.append([
		# 	effect_range, num_inserts,
		# 	float(sum(inner_results)) / num_iters,
		# 	(end - start)/(num_iters * num_steps)
		# ])
		# df = pd.DataFrame(outer_results, columns=["effect_range", "num_insertions", "pct_rule_discovery", "runtime"])
		# df.to_csv("effect_range_benchmark_far_events.csv")

	if args.sandbox:
		# search_parameter_space()
		score, num_events, models = run_experiments(rulesets['breakout'], 100, parameters, 10)
		embed()

		# Code for benchmarking effect range prior
		# from time import time
		# results = []
		# for n in (10, 25, 50, 100):
		# 	for e in (1, 2, 3, 5, 10, 15):
		# 		logging.info("Effect range: {}".format(e))
		# 		start = time()
		# 		num_iters = 100
		# 		score, num_events, models = run_experiments(rulesets['breakout'], n, parameters, num_iters, e)
		# 		end = time()
		# 		results.append([
		# 			n, e,
		# 			(end - start)/num_iters,
		# 			score
		# 		])
		# 		print
		# 		print
		# 		print
        #
		# df = pd.DataFrame(results, columns=[
		# 	"num_steps",
		# 	"effect_range",
		# 	"runtime",
		# 	"avg_score"
		# ])
		# df.to_csv("effect_range_benchmark_sandbox.csv")

	if args.formatted_sandbox:
		rules = rulesets['zelda']
		num_timesteps=100
		generated_states = generate_states(rules, num_timesteps)
		## generate 'real' state_action history
		score, model = run_inference(rules=rules, parameters=parameters, state_action_history=[], generated_states=generated_states)
		embed()
