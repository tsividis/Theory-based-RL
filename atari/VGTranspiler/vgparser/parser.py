from lark import Lark, Transformer
from collections import defaultdict

from grammar import *

# grammar = open('vgdlgrammar.g').read()
class Tree2PyVGDL(Transformer):
	'''
	Grabs a VGDL lark tree (example.vgdl) and transforms it into a JSON file
	containing the appropraite values for the properties of various game 
	objects.

	Does not produce game objects.
	'''
	def header(self, header):
		name = header[0]
		props = header[1] if len(header) > 1 else {}
		header = {'name': header[0]}
		header.update(props)
		return header

	# Level
	#####################
	def level(self, level):
		return LevelData(*level)

	def instances(self, instances):
		class_instances = []
		for instance_list in instances:
			class_instances += instance_list
		return class_instances

	def class_instances(self, (name, props)):
		return [VGDLObjectData(name, **prop) for prop in props]

	def instance_descs(self, descs):
		return descs

	def alias(self, (name, )):
		return name

	def instance(self, desc):
		props = {}
		if len(desc) == 3:
			props['alias'] = desc[1]
			props.update(desc[2])
		if len(desc) == 2:
			if isinstance(desc[1], dict):
				props.update(desc[1])
			else:
				props['alias'] = desc[1]
		x, y, a = desc[0]
		props.update({'position': (x, y), 'orientation': a})
		return  props

	#####################
	#

	# Game
	#####################
	def game(self, game):
		return GameData(*game)

	def game_body(self, args):
		body = {}
		for arg in args:
			body.update(arg)
		return body
	######################
	#

	# Classes 
	###################
	def classes(self, (classes, )):
		return {'classes': classes}

	def vgdlclasses(self, vgdlclasses):
		return vgdlclasses

	def vgdlclass(self, vgdlclass):
		children = vgdlclass[1] if len(vgdlclass) > 1 else []
		vgdlclass = vgdlclass[0]
		vgdlclass['children'] = children
		return VGDLClassData(**vgdlclass)

	def class_desc(self, class_desc):
		desc = {}
		desc['name'] = class_desc[0]
		desc['props'] = {}
		for prop in class_desc[1:]:
			desc['props'].update(prop)
		return desc
	####################
	# 

	# Groups 
	####################
	def groups(self, groups):
		return {'groups': groups}
		
	def group(self, vgdlgroup):
		name = vgdlgroup[0]
		props = vgdlgroup[1:]
		if props: props = props[0]
		return GroupData(name, props)
	####################
	#

	# Rules 
	###################
	def rules(self, rules):
		return {'rules': rules}

	def selector(self, selector):
		return selector

	def start_rule(self, rule):
		if len(rule) == 2:
			return RuleData(*rule, flag=RuleData.START)
		return RuleData(rule[0], rule[2], selector=rule[1][0], flag=RuleData.START)

	def rule(self, rule):
		if len(rule) == 2:
			return RuleData(*rule, flag=RuleData.WHILE)
		return RuleData(rule[0], rule[2], selector=rule[1][0], flag=RuleData.WHILE)

	def end_rule(self, rule):
		if len(rule) == 2:
			return RuleData(*rule, flag=RuleData.END)
		return RuleData(rule[0], rule[2], selector=rule[1][0], flag=RuleData.END)

	def effects(self, effects):
		return effects

	def conditions(self, conditions):	
		return conditions

	def condition(self, condition):
		sign = condition[0] if len(condition) > 1 else "pos"
		condition = condition[-1]
		condition['sign'] = sign
		return ConditionData(**condition)

	def effect(self, (effect, )):
		return EffectData(**effect)
	###################
	#

	# Termination Rules 
	###################
	def terminationrules(self, terminationrules):
		return {'termination_rules': terminationrules}

	def terminationrule(self, terminationrule):
		return TerminationRule(*terminationrule)
		
	###################
	#

	# Action Sets
	###################
	def actionsets(self, actionsets):
		return {'action_sets': actionsets}

	def actionset(self, actionset):
		name, mappings = actionset
		return ActionSetData(name, mappings)

	def mappings(self, mappings):
		return mappings

	def mapping(self, (key_inputs, actions)):
		return MappingData(key_inputs, actions)

	def mapping_start(self, (key_inputs, actions)):
		return MappingData(key_inputs, actions, press_type=PressType.START)

	def mapping_end(self, (key_inputs, actions)):
		return MappingData(key_inputs, actions, press_type=PressType.END)

	def actions(self, actions):
		return actions

	def action(self, (action, )):
		return ActionData(**action)

	def key_inputs(self, key_inputs):
		return key_inputs

	def key_input(self, (name, )):
		return KeyInputData(name)

	###################
	#

	def function(self, (name, params)):
		return {'name': name, 'params': params}

	def params(self, params=[]):
		return params

	def param(self, (param, )):
		return param

	def props(self, props):
		return {k: v for d in props for k, v in d.items()}


	def prop(self, (key, value)):
		return {key: value}

	def comp(self, (key, value)):
		return {key: value}

	def value(self, (value, )):
		return value

	def vector(self, values):
		return tuple(values)

	def string(self, (string, )):
		return str(string)

	def number(self, (number, )):
		return float(number)

	neg = lambda self, _: "neg" # lambda func: not func()

	true = lambda self, _: True
	false = lambda self, _: False

	eq = lambda self, _: "eq" # lambda x, y: x == y
	lt = lambda self, _: "lt" # lambda x, y: x < y
	gt = lambda self, _: "gt" # lambda x, y: x > y
	ne = lambda self, _: "ne" # lambda x, y: x != y
	le = lambda self, _: "le" # lambda x, y: x >= y
	ge = lambda self, _: "ge" # lambda x, y: x <= y

	none = lambda self, _: None

class VGDLParser(object):
	'''
	Class used to expose and use methods for parsing the non-JSON VGDL 
	description into a lark tree.
	'''
	def __init__(self):
		from vgdl import grammar

		self._game_parser = Lark(grammar, 
									  start='game',
									  parser='lalr',
									  transformer=Tree2PyVGDL())

		self._level_parser = Lark(grammar, 
									  start='level',
									  parser='lalr',
									  transformer=Tree2PyVGDL())

	def parse_game(self, game_desc):
		''' 
		Returns a Game object (expected to be able to return a JSON of the game_desc).
		Look at VGTranspiler/examples/game_description.json for example of JSON structure.

		game_desc -- raw string (expected to be read from the .vgdl file)
		'''
		return self._game_parser.parse(game_desc)

	def parse_level(self, level_desc):
		''' 
		Returns a Level object (expected to be able to return a JSON of the level_desc). 
		Look at VGTranspiler/examples/level_description.json for example of JSON structure.

		level_desc -- raw string (expected to be read from the .lvl file)
		'''
		return self._level_parser.parse(level_desc)



if __name__ == '__main__':
	vgdl_parser = VGDLParser()