"""
DEPENDENCIES
"""
from vgparser.parser import VGDLParser
from lexicon import vgdl
from lexicon.lexicon import new_lexicon
from lexicon.components import Actionset
from engine.vgdl_object import VGDLObject, Resource, Inventory
from engine.scene import BasicScene
from engine.game import BasicGame
from vgengine.systems.control import Mapping, PressType
from vgengine.systems import physics
from Queue import Queue


vgdl_parser = VGDLParser()

def parse_vgdl_file(vgdl_file):
	"""
	Converts vgdl_file to python dict, json-ifiable.
	"""
	with open(vgdl_file) as f:
		game_desc = vgdl_parser.parse_game(f.read()).toJSON()
	return game_desc

def parse_lvl_file(lvl_file):
	"""
	Converts lvl_file to python dict, json-ifiable.
	"""
	with open(lvl_file) as f:
		scene_desc = vgdl_parser.parse_level(f.read()).toJSON()
	return scene_desc

class VGDLTranspiler(object):
	"""
	Given game description and scene description dictionaries
	and lexicon module to interpret them with, VGDLTranspiler
	builds a playable VGEngine scene.

	INPUTS:
		> `lexicon`: object that contains the dictionaries:
			Used for parsing
				effects = {predefined}
				conditions = {predefined}
				actions = {predefined}
				inputs = {predefined}
				components = {predefined}

			Added during parsing
				classes = {}
				groups = {}
				collections = {}
				rules = {}

		> `game_desc`: VGDL game description dictionary.
		> `scene_desc`: VGDL scene description dictionary.

	OUTPUT: `self.game`. Run the game at 60 FPS via `self.game.run(60)`.
	"""
	def __init__(self, lexicon):
		self.lexicon = lexicon.copy()
		self.games = {}
		self.lexicon.collections.update({'VGDLObject': vgdl.VGDLCollection('VGDLObject')})
		self.lexicon.classes.update({'VGDLObject': vgdl.VGDLClass('VGDLObject', VGDLObject)})

	"""
	PUBLIC ATTRIBUTES
	"""
	def update_lexicon(self, game_desc):
		'''
		Updates lexicon by taking game_desc and builds the mapping between
		the objects in the lexicon.

		game_desc -- json representation of the game description
		'''
		self.lvl_props = {}
		# Creates mapping between game name and properties of the game
		self._update_games(**game_desc['props'])
		game_desc = game_desc['descriptions']
		# Order matters (because the classes take action sets and
		# the rules take classes)!
		self._update_actionsets(game_desc["action_sets"])
		self._update_classes(game_desc["classes"])
		# self.lexicon.groups.update(self._build_groups(game_desc["groups"]))

		self.lexicon.rules.update(self._build_rules(game_desc["rules"]))
		self.lexicon.termination_rules.update(self._build_termination_rules(
										game_desc["termination_rules"]))

	def build_scene(self, scene_desc):
		'''
		Goes through JSON and creates instances of game objects and adds
		instances to a scene and returns a scene.

		scene_desc -- JSON representation of the lvl description
		'''
		scene_desc['props'].update(self.lvl_props)
		return self._build_scene(**scene_desc)

	"""
	PRIVATE METHODS
	"""

	def _build_scene(self, props, instances, groups={}):
		scene = BasicScene(lexicon=self.lexicon, **props)
		for instance_desc in reversed(instances):
			instance = self._build_instance(**instance_desc)
			scene.add_instance(instance)

		return scene

	def _update_games(self, name, game_type, **props):
		self.lvl_props = props
		self.games[name] = (game_type, props)

	def _update_actionsets(self, action_sets):
		'''
		For each action set per character, creates a mapping between the keys pressed
		and the functions that define the action.
		'''
		for action_set in action_sets:
			action_set = self._build_action_set(**action_set)
			self.lexicon.components['actionset'].update(action_set)

	def _build_action_set(self, name, mappings):
		'''
		Creates a class of an action set.
		'''
		mappings = self._build_mappings(mappings)
		action_set = type(name, (Actionset, ), {'mappings': mappings})
		action_set.name = name
		return {name: action_set}

	def _build_mappings(self, mappings):
		all_mappings = []
		for mapping in mappings:
			all_mappings.append(self._build_mapping(**mapping))
		return all_mappings

	def _build_mapping(self, inputs, actions, press_type):
		inputs = self._build_inputs(inputs)
		action = self._compose_actions(actions)
		return Mapping(inputs, action, PressType(press_type))

	def _build_inputs(self, inputs):
		return [self.lexicon.inputs[input_name] for input_name in inputs]

	def _compose_actions(self, actions):
		actions = [self._build_action(**action) for action in actions]
		return vgdl.FunctionComposition(*actions)

	def _build_action(self, name, params):
		action = self.lexicon.actions[name]
		return action(*params)

	def _update_classes(self, classes_desc):
		for class_desc in classes_desc:
			self._build_class(self.lexicon.classes['VGDLObject'], **class_desc)

	def _build_class(self, parent, name, props, children=[]):
		"""
		Recursively builds a new VGDLObject type from a given description.
		"""
		properties, components, resources, inventory = self._split_properties(props)

		# create new class constructor.
		new_class = vgdl.VGDLClass(name, parent, components, properties, resources)

		# add class to the lexicon
		self.lexicon.classes[name] = new_class
		parent_collection = self.lexicon.collections[parent.name]
		self.lexicon.collections[name] = vgdl.VGDLCollection(name, parent_collection)

		for child in children:
			child['props'].update(props)
			self._build_class(new_class, **child)

		return new_class

	def _split_properties(self, properties):
		props = {}
		comps = []
		resources = {}
		inventory = {}
		for prop, value in properties.iteritems():
			if prop in self.lexicon.components:
				name = value['name']
				args = value['params']
				comps.append(self._build_component(prop, name, *args))
			elif isinstance(value, dict):
				if value['name'] == 'RESOURCE':
					resources[prop] = Resource(*value['params'])
				if value['name'] == 'INVENTORY':
					resources[prop] = Inventory(*value['params'])
			else:
				props[prop] = value
		return props, comps, resources, inventory

	def _build_component(self, component, name, *args):
		return vgdl.VGDLComponent(self.lexicon.components[component][name], *args)

	def _build_props(self, props):
		property_values = {}
		for prop_name, value in props.iteritems():
			prop_value = self._build_property_value(prop_name, value)
			if prop_value:
				property_values[prop_name] = prop_value
		return property_values

	def _build_components(self, components):
		component_values = {}
		for comp_name, component in components.items():
			comp_value = self._build_component_value(comp_name, component)
			if comp_value:
				component_values[comp_name] = comp_value
		return component_values

	def _build_property_value(self, name, value):
		# if name not in self.lexicon.properties:
		# 	self._raise_lexical_error("property", name)
		# elif value not in self.lexicon.properties[name].space:
		# 	self._raise_property_error(name,value)
		# else:
		if name not in self.lexicon.properties:
			if name not in self.lexicon.components:
				self._dump_lexical_error("property", name)
			return None
		if value not in self.lexicon.properties[name].space:
			self._raise_property_error(name, value)
		return vgdl.VGDLPropertyValue(self.lexicon.properties[name], value)

	def _build_component_value(self, name, value):
		if isinstance(value, dict):
			args = value['params']
			value = value['name']
		else:
			args = []

		if name not in self.lexicon.components:
			if name not in self.lexicon.properties:
				self._dump_lexical_error("component", name)
			return None
		if value not in self.lexicon.components[name].space:
			self._raise_property_error(name, value)

		return vgdl.VGDLPropertyValue(self.lexicon.components[name], value, *args)

	def _build_groups(self, groups_desc):
		return {k: v for group in groups_desc for k, v in self._build_group(**group).items()}

	def _build_group(self, name, props):
		components = self._build_components(props)
		properties = self._build_props(props)
		self.lexicon.collections[name] = vgdl.VGDLCollection(name)
		return {name: vgdl.VGDLGroup(name, properties, components)}

	def _build_rules(self, rules):
		return {'Rule%i' % i: self._build_rule('Rule%i' % i, **rule) for i, rule in enumerate(rules)}

	def _build_rule(self, name, conditions, effects, selector, flag=vgdl.Rule.WHILE):
		'''
		TODO: flag is not used.
		'''
		conditions = [self._build_condition(**condition) for condition in conditions]
		effects = [self._build_effect(**effect) for effect in effects]
		selector = [self._build_condition(**condition) for condition in selector] if selector else None
		return vgdl.Rule(name, conditions, effects, selector, flag)

	def _build_condition(self, name, params, sign='pos'):
		condition = self.lexicon.conditions[name]
		return self._build_function(condition, params, sign)

	def _build_effect(self, name, params):
		effect = self.lexicon.effects[name]
		return self._build_function(effect, params)

	def _build_function(self, function, params, sign='pos'):
		return function(*params,sign=sign)

	def _parse_args(self, params, types):
		return [vtype.parse_arg(self.lexicon, arg)
							for arg, vtype in zip(params, types)]

	def _build_termination_rules(self, termination_rules):
		return {'TerminationRule%i' % i: self._build_rule('TerminationRule%i' % i, **rule) for i, rule in enumerate(termination_rules)}

	# def _build_termination_rule(self, conditions, effects=[]):



	def _build_instance(self, class_name, position, orientation=0, **kwargs):
		'''
		Returns an instance that is a subclass of VGDLObject (like 'Barrier' or 'Player')
		'''
		vgdl_class = self.lexicon.classes[class_name]
		return vgdl_class(position, orientation, **kwargs['props'])



	def _dump_lexical_error(self, word_type, word):
		print '%s "%s" not in lexicon' % (word_type, word)


	def _raise_lexical_error(self, word_type, word):
		raise LexicalError(self._dump_lexical_error(word_type, word))

	def _raise_property_error(self, name, value):
		error_msg = "%s is not a valid value for the %s property." % (value, name)
		raise AttributeError(error_msg)




class LexicalError(Exception):
	pass
