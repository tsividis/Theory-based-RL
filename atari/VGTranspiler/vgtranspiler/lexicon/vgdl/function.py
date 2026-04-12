from collection import VGDLCollection
from vgdl_object import VGDLObject

from collections import defaultdict

from cbd.event import Event as _Event
from IPython import embed


# A VGDLFunction is used to create a callback
# Initialize it with a function and the types the function takes
# When you call the function, pass in the VGDLGame object and
# the args from the description.

# This grabs the appropriate game variables and returns a callback
class VGDLFunction(object):
	def __init__(self, function, *vgdl_types):
		super(VGDLFunction, self).__init__()
		self._function = function
		self._vgdl_types = tuple(vgdl_types)

	def __call__(self, *vgdl_args):
		arg_pairs = zip(self._vgdl_types, vgdl_args)
		def call_back(scene):
			args = [vtype.parse_arg(scene, vgdl_arg) for vtype, vgdl_arg in arg_pairs]
			return self._function(scene, *args)
		return call_back

	def __repr__(self):
		return '<type: VGDLFunction>'

def vgdlfunction(*vgdl_types):
	def fsetter(function):
		return VGDLFunction(funtion, *vgdl_types)
	return fsetter

class ComponentFunction(object):
	pass

class Action(VGDLFunction):
	pass

def FunctionComposition(*actions):
	def composition(*args):
		for action in actions:
			action(*args)
	return composition


class Condition(VGDLFunction):
	def __call__(self,*vgdl_args,**kwargs):
		'''
		Returns whether condition is True or False and tracks what collections
		were involved in the condition.
		'''
		sign = kwargs.pop('sign',None)
		def recursive_call(scene, arg_pairs, args=[]):
			if not arg_pairs:
				return self._function(scene, *args), defaultdict(lambda : set())

			final_result = False
			instances = defaultdict(lambda : set())
			vtype, vgdl_arg = arg_pairs[0]

			arg = vtype.parse_arg(scene.lexicon, vgdl_arg)
			if vtype == VGDLObject:
				for instance in arg:
					result, inst_results = recursive_call(scene, arg_pairs[1:], args + [instance])
					if result:
						final_result = True
						instances[vgdl_arg].add(instance)
						for inst_result, insts in inst_results.items():
							instances[inst_result].update(insts)
			else:
				result, inst_results = recursive_call(scene, arg_pairs[1:], args + [arg])
				if result:
					final_result = True
					for inst_result, insts in inst_results.items():
						instances[inst_result].update(insts)

			return final_result, instances

		arg_pairs = zip(self._vgdl_types, vgdl_args)
		condition_name = self._function.__name__
		def call_back(scene,sign=sign):
			collections = scene.lexicon.collections.copy()
			result, instances = recursive_call(scene, arg_pairs)
			if result:
				scene.ground_truth_conditions[scene.timestep].add((condition_name, tuple(sorted([i[1] for i in arg_pairs[0:2]])+[i[1] for i in arg_pairs[2:]])))
			collections.update(instances)
			if sign == 'pos':
				return result, collections
			elif sign == '~':
				return not(result), collections
			else:
				raise ValueError("Sign is neither 'pos' nor 'neg'. Check sign value being passed into Condition!")

		return call_back

def condition(*vgdl_types):
	def csetter(function):
		return Condition(function, *vgdl_types)
	return csetter


# Literally just creating types...
class Effect(VGDLFunction):
	def __init__(self, function, *vgdl_types):
		assert vgdl_types.count(VGDLObject) <= 1, 'Cannot create effect applying to multiple instances'
		super(Effect, self).__init__(function, *vgdl_types)

	def __call__(self, *vgdl_args,**kwargs):
		'''
		The game_conditioned should contain the classes and groups objects
		after they have been conditioned on. It should be similar to a game object,
		in that it contains the 'global' game fields: 'classes' and 'groups'
		'''
		arg_pairs = zip(self._vgdl_types, vgdl_args)
		effect_name = self._function.__name__
		def effect_call_back(scene, event):
			scene.ground_truth_effects[scene.timestep].add((effect_name, tuple([i[1] for i in arg_pairs])))
			instances = None
			args = []
			for i, (vtype, vgdl_arg) in enumerate(arg_pairs):
				arg = None
				if vtype == VGDLObject:
					instances = vtype.parse_arg(event, vgdl_arg)
					instance_index = i
					args.append(None)
				else:
					args.append(vtype.parse_arg(scene.lexicon, vgdl_arg))
			if instances:
				for instance in instances:
					args[instance_index] = instance
					self._function(scene, *args)
			elif instances == None:
				self._function(scene, *args)
		return effect_call_back

def effect(*vgdl_types):
	def esetter(function):
		return Effect(function, *vgdl_types)
	return esetter

class Rule(object):
	'''
	Mapping between condition and effect. The Effect will always apply
	to the narrowest scope with respect to the Condition. For example,
	if Collision(Mario, Gumba) > Kill(Gumba), the Rule will kill the
	single Gumba instance involved in tripping the Condition but if the
	Effect is Kill(Turtle), it will kill all Turtles because the Condition has
	no knowledge of a single Turtle instance.

	TODO: flag is not used but needs to be implemented as both a property and
	parameter for a function.
	'''
	START = 0
	WHILE = 1
	END = 2
	def __init__(self, name, conditions, effects, selector=None, flag=1):
		self.rule_name = name
		self.conditions = conditions
		self.effects = effects
		self.selector = selector

	def call_back(self, scene, event):
		'''
		call_back is the execution of effects
		'''
		for effect in self.effects:
			effect(scene, event)

	def trigger_event(self, scene, **kwargs):
		scene.events.push(_Event(self.rule_name, **kwargs))

	def __call__(self, scene):
		'''
		When you __call__ rule, you are checking if conditions are True
		or False
		'''
		results = []
		all_collections = defaultdict(lambda : set())
		for condition in self.conditions:
			result, collections = condition(scene)
			if not result:
				return
			else:
				for name, insts in collections.items():
					if isinstance(insts, VGDLCollection):
						all_collections[name] = insts

					if isinstance(insts, set):
						if name in all_collections:
							all_collections[name] = all_collections[name].intersection(insts)
						else:
							all_collections[name] = insts

		# If nothing matches.
		if any(isinstance(s, set) for _, s in all_collections.items()):
			if all(len(s) == 0 for _, s in all_collections.items() if isinstance(s, set)):
				return

		if self.selector:
			all_collections = defaultdict(lambda : set())

			for condition in self.selector:
				result, collections = condition(scene)

				if result:
					for name, insts in collections.items():
						if isinstance(insts, VGDLCollection):
							all_collections[name] = insts

						if isinstance(insts, set):
							if name in all_collections:
								all_collections[name] = all_collections[name].intersection(insts)
							else:
								all_collections[name] = insts

		self.trigger_event(scene, collections=all_collections)
