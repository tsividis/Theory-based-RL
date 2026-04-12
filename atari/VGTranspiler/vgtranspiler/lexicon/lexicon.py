import vgdl as _vgdl

import conditions as _conditions
import effects as _effects
import games as _games
import actions as _actions
import components as _components

from vgtranspiler.engine.vgdl_object import VGDLObject
from vgtranspiler.lexicon.vgdl import VGDLProperty

from collections import namedtuple as _nt

import copy

def _upper(str):
	return str.upper()

def _default(str):
	return str

def _capitalize(str):
	return str.capitalize()

def _lower(str):
	return str.lower()

def _parse_module_class_globals(module, case=_default):
	return {case(k): _parse_module_class(v) for k, v in 
					_parse_module_globals(_components, case=_upper).iteritems()}

def _parse_module_globals(module, case=_default):
	return {case(name): obj for name, obj in module.__dict__.items() 
				if name not in _vgdl.__dict__ and name[0].istitle()}

def _parse_module_class(module_class, case=_default):
	return {case(name): obj for name, obj in module_class.__dict__.items()
				if name[0].istitle() and any(issubclass(obj, base) for base in module_class.__bases__)}

def _parse_object_properties():
	return {
		name: prop
		for name, prop in VGDLObject.__dict__.items()
		if isinstance(prop, VGDLProperty)
	}

default_inputs = _components.Controller.default_inputs

class Lexicon(_nt('Lexicon', ['conditions', 'effects',
	'components','actions','collections',
	'classes','groups', 'properties',
	'rules','termination_rules','inputs'])):
	'''
	Maps a string names of different rules, classes, conditions, etc.
	(found in VGDL descriptions) to their respective python functions.

	Classes get added to the lexicon at the time of parsing (this can also
	be done midgame).
	'''
	def copy(self):
		return Lexicon(*[copy.deepcopy(d) for d in self])

# Create a base lexicon we can create copies from
base = Lexicon(conditions=_parse_module_globals(_conditions),
				effects=_parse_module_globals(_effects),
				components=_parse_module_class_globals(_components, case=_lower), 
				actions=_parse_module_globals(_actions),
				properties=_parse_object_properties(),
				collections={}, classes={}, groups={},
				rules={}, termination_rules={}, inputs=default_inputs.copy())

def new_lexicon():
	return base.copy()