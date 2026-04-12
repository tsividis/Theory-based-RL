"""
likelihood.py
-----
Functions to evaluate state mismatch and log-likelihood.

Hyperparameters:
	EPSILON: log_likelihood parameter.
	MISSING_OBJECT_PENALTY: penalty magnitude for missing object.
	POS_MISMATCH_WEIGHT: multiplier of euclidean distance between two instance's position.
"""

import numpy as np
from scipy.spatial import distance

EPSILON = 1e-8
MISSING_OBJECT_PENALTY = 1e-7
POS_MISMATCH_WEIGHT = 1 # multiplied by euclidean distance between positions in the two states
# VEL_MISMATCH_WEIGHT = 0.01 # multiplied by the magnitude of the vector difference between velocities

def error_signal(observable_state, theory_state, instance_name=None, initial_state={}, verbose=False):
	"""	Returns a score of how the mismatch betwen two states; Higher score is worse.

	Error signal has two hyperparameters defined at the top of this file:
		MISSING_OBJECT_PENALTY: penalty magnitude for missing object.
		POS_MISMATCH_WEIGHT: multiplier of euclidean distance between two instance's
			position.

	Args:
		observable_state (dict): a description of the actual state.
		theory_state (dict): a description of the theory (simulated) state.
		instance_name (string, optional): restrict error signal to this instance name.
			Defaults to None; all instances are considered.

	Returns:
		float: mismatch score between states.
	-----
	NOTE(JP): a good debugging strategy is to add initial state in the log that compares
	real vs imagined position of an object that produced an error signal.
	"""
	score = 0
	observed_instances = observable_state['instances']
	theory_instances = theory_state['instances']
	if verbose:
		CLASS_OF_INTEREST = "777"

	# keep track of theory ids
	theory_ids = set(theory_instances)
	for instance_id, instance_state in observed_instances.iteritems():

		# Only calculate error for objects of interest
		if instance_name and not instance_state['name'] == instance_name:
			continue

		# NOTE(JP): instance exists in real_state but not in theory_state.
		if instance_id not in theory_instances:
			if verbose:
				if instance_name == CLASS_OF_INTEREST:
					print "t: {} - object ID: {} REAL position: {} // direction: {} - missing in imagined state.".format(
						observable_state["timestep"],
						instance_id,
						instance_state['position'],
						instance_state['direction'],
					)

			score += MISSING_OBJECT_PENALTY
			continue

		# NOTE(JP): Object in imagined state has a different class.
		if theory_instances[instance_id]["name"] != instance_name:
			if verbose:
				if instance_name == CLASS_OF_INTEREST:
					print "t: {} - object ID: {} - inconsistent class name in theory".format(observable_state["timestep"], instance_id)
			continue

		# Remove elements that have been evaluated from theory_ids.
		# Will be used to add object missing penalty.
		theory_ids.remove(instance_id)

		# penalty for position mismatch
		score += distance.euclidean(instance_state['position'], theory_instances[instance_id]['position']) * POS_MISMATCH_WEIGHT

		if verbose:
			if (
				instance_name == CLASS_OF_INTEREST
				and distance.euclidean(instance_state['position'], theory_instances[instance_id]['position']) * POS_MISMATCH_WEIGHT > 1
			):
				print "t: {} - object ID: {} - error_signal: {} REAL pos: {} IMAGINED pos: {} // direction: {}".format(
					observable_state["timestep"],
					instance_id,
					distance.euclidean(instance_state['position'], theory_instances[instance_id]['position']),
					instance_state['position'],
					theory_instances[instance_id]['position'],
					instance_state['direction'],
				)

	for _id in theory_ids:
		if instance_name:
			continue
		if verbose:
			# NOTE(JP): instance exists in theory_state but not in real_state
			if instance_name == CLASS_OF_INTEREST:
				print "t: {} - object ID: {} - missing in real state".format(observable_state["timestep"], instance_id)
		score += MISSING_OBJECT_PENALTY

	return score



def appx_eq(a, b, error=5):
	return abs(a-b) <= error

def log_likelihood(observable_state, theory_state, error=0):
	"""
	Pass in two state objects, where each state object has key for instances
	"""
	log_one = np.log(1-EPSILON)
	log_zero = np.log(EPSILON)
	log_sum = 0
	observed_instances = observable_state['instances']
	theory_instances = theory_state['instances']

	# keep track of theory ids
	theory_ids = set(theory_instances)
	for instance_id, instance_state in observed_instances.iteritems():
		# print 'comparing %r to %r' % (instance_state['position'], theory_instances[instance_id]['position'])

		if instance_id not in theory_instances:
			# print 'instance id not in theory'
			# instance exists in real_state but not in theory_state
			log_sum += log_zero
			continue

		elif distance.euclidean(instance_state['position'], theory_instances[instance_id]['position']) > error:
			# print 'instance positions are not equal (given equality function)'
			# print real_position, hyp_position
			# print distance.euclidean(real_position, hyp_position)
			log_sum += log_zero
		else:
			# print 'instance positions are considered equal'
			# print instance_state['position'], theory_instances[instance_id]['position']
			log_sum += log_one
		theory_ids.remove(instance_id)

	for _id in theory_ids:
		# instance exists in theory_state but not in real_state
		log_sum += log_zero

	return log_sum

if __name__ == '__main__':
	real_state = {'instances': {1: {'position': (0, 0), 'velocity': (0,0)}}}
	theory_state = {'instances': {1: {'position': (0, 0), 'velocity': (0,0)}}}
	print np.exp(log_likelihood(real_state, theory_state))

#--- error_signal tests. not exhaustive at all
	print "\n** Beginning error_signal tests **\n"

	print "matching states score:" , error_signal(real_state, theory_state)

	real_state = {'instances': {1: {'position': (0, 1), 'velocity': (0,0)}}}
	e = error_signal(real_state, theory_state)
	print "position mismatch of 1 unit score:" , e
	real_state = {'instances': {1: {'position': (0, 0), 'velocity': (0,0)}}}
	theory_state = {'instances': {1: {'position': (0, 1), 'velocity': (0,0)}}}
	assert appx_eq(e, error_signal(real_state, theory_state), EPSILON), "error_signal is not symmetric!!"

	# velocity tests
	# real_state = {'instances': {1: {'position': (0, 0), 'velocity': (1,0)}}}
	# theory_state = {'instances': {1: {'position': (0, 0), 'velocity': (0,0)}}}
	# e = error_signal(real_state, theory_state)
	# print "velocity mismatch score:" , e
	# real_state = {'instances': {1: {'position': (0, 0), 'velocity': (0,0)}}}
	# theory_state = {'instances': {1: {'position': (0, 0), 'velocity': (1,0)}}}
	# assert appx_eq(e, error_signal(real_state, theory_state), EPSILON), "error_signal is not symmetric!!"
