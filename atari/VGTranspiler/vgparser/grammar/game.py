'''
Internal, python representations of the VGDL descriptions. Simply a level
of abstraction between non-JSON VGDL descriptions and game objects.

Does not produce game objects.
'''

from enum import Enum as _Enum

KEYWORDS = ['classes', 'rules', 'groups', 'termination_rules', 'action_sets']

class FuncObjData(object):
	def __init__(self, name, params):
		self.name = name
		self.params = params

	def toJSON(self):
		return {'name': self.name, 'params': self.params}

class GameData(object):
	'''
	Stores classes, rules, groups, conditions, effects, and action sets of a game
	(everything about a game except the physical locations of objects
	and layout of the level).
	'''
	def __init__(self, header, body):
		self.__dict__.update({'props': header})
		self.__dict__.update({'descriptions': body})

	def toJSON(self):
		json = {'props': self.props,
				'descriptions': {K : [] for K in KEYWORDS}
			   }
		for key, item in self.descriptions.items():
			json['descriptions'][key] = [v_type.toJSON() for v_type in item]

		return json

# Group and VGDLClass
class GroupData(object):
	def __init__(self, name, props={}):
		self.name = name
		self.props = {}
		self.props.update(props)

	def toJSON(self):
		return {'name': self.name, 'props': self.props}

class VGDLClassData(GroupData):
	def __init__(self, name, props={}, children=[]):
		super(VGDLClassData, self).__init__(name, props)
		self.children = children[:]

	def toJSON(self):
		json = {}
		json.update(super(VGDLClassData, self).toJSON())
		json['children'] = [child.toJSON() for child in self.children]
		return json

	def __str__(self):
		return 'VGDLClass: %s%r' % (self.name, self.props)

	def __repr__(self):
		return self.__str__()

#Action Sets
class ActionSetData(object):
	def __init__(self, name, mappings):
		self.name = name
		self.mappings = mappings[:]

	def toJSON(self):
		return {'name': self.name,
				'mappings': [mapping.toJSON() for mapping in self.mappings]}

class PressType(_Enum):
	START = 0
	WHILE = 1
	END   = 2

class MappingData(object):
	def __init__(self, key_inputs, actions, press_type=PressType.WHILE):
		# print key_inputs, actio
		self.press_type = press_type
		self.key_inputs = key_inputs
		self.actions = actions

	def toJSON(self):
		return {
				'press_type': self.press_type.value,
				'inputs' : [ki.toJSON() for ki in self.key_inputs],
				'actions': [act.toJSON() for act in self.actions]
			   }

class ActionData(FuncObjData):
	def __init__(self, name, params):
		super(ActionData, self).__init__(name, params)

class KeyInputData(object):
	def __init__(self, name):
		self.name = name

	def toJSON(self):
		return self.name

#Rules
class RuleData(object):
	'''A condition > effect container'''
	START = 0
	WHILE = 1
	END = 2
	def __init__(self, conditions, effects, selector=None, flag=1):
		self.conditions = conditions[:]
		self.effects = effects[:]
		self.selector = selector[:] if selector else None
		self.flag = flag

	def toJSON(self):
		return {"conditions": [condition.toJSON() for condition in self.conditions],
				"effects": [effect.toJSON() for effect in self.effects],
				"selector": [condition.toJSON() for condition in self.selector] if self.selector else None,
				"flag": self.flag}

class TerminationRuleData(RuleData):
	'''A special kind of rule that ends the game (as well as optional effects)'''
	def __init__(self, conditions, effects=[]):
		super(TerminationRuleData, self).__init__(conditions, effects)

class ConditionData(FuncObjData):
	def __init__(self, name, params, sign="pos"):
		super(ConditionData, self).__init__(name, params)
		self.sign = sign

	def toJSON(self):
		json = super(ConditionData, self).toJSON()
		json['sign'] = self.sign
		return json

class EffectData(FuncObjData):
	def __init__(self, name, params):
		super(EffectData, self).__init__(name, params)