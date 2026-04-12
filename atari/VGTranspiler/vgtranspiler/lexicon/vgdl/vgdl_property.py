from collections import Iterable
from numbers import Number
from vgengine.systems import physics

import random

##if there's a defined dict and you pass it in to the VGDLProperty as an fmap, then you have a defined fmap for the object


Color= {
'CYAN'   : (0, 255, 255),
'GREEN' : (129, 199, 132),
'BLUE' : (25, 118, 210),
'RED' : (255,0,0),
'RED2' : (254,0,0),
'GREY' : (69, 90, 100),
'GRAY' : (69, 90, 100),
'GREY2' : (69, 90, 101),
'GRAY2' : (69, 90, 101),
'GREY3' : (69, 90, 102),
'GRAY3' : (69, 90, 102),
'WHITE' : (250, 250, 250),
'BROWN' : (109, 76, 65),
'BLACK' : (55, 71, 79),
'ORANGE' : (230, 81, 0),
'ORANGE2' : (229, 81, 0),
'ORANGE3' : (231, 81, 0),
'ORANGE4' : (231, 82, 0),
'YELLOW' : (255, 245, 157),
'YELLOW2' : (254, 245, 157),
'PINK' : (255, 138, 128),
'GOLD' : (255, 196, 0),
'LIGHTRED' : (255, 82, 82),
'LIGHTORANGE' : (255, 112, 67),
'LIGHTBLUE' : (144, 202, 249),
'LIGHTGREEN' : (185, 246, 202),
'LIGHTGRAY' : (207, 216, 220),
'LIGHTGREY' : (207, 216, 220),
'DARKGRAY' : (68, 90, 100),
'DARKGREY' : (68, 90, 100),
'DARKBLUE' : (1, 87, 155),
'PURPLE' : (92, 107, 192),
'FUCHSIA': (255, 255, 0),
'REDBROWN': (120, 20, 5),
}

rgb2Color = {v:k for k,v in Color.items()}

BodyType = {
"STATIC": physics.Body.STATIC,
"KINEMATIC": physics.Body.KINEMATIC,
"DYNAMIC": physics.Body.DYNAMIC
}

Velocity = {
	"LEFT":	 (-30,0),
	"RIGHT": (30,0),
	"UP":  	 (0, -30),
	"DOWN":	 (0, 30)
}


class VGDLProperty(object):
	"""
	The VGDLProperty class used for assigning properties to a VGDLObject.
	"""
	def __init__(self, fget=None, fset=None, fdel=None, doc=None, space={}, fmap={}):
		for value in fmap.values():
			if value not in space:
				raise AttributeError("fmap contains mappings to values not in space.")
		self.fget = fget
		self.fset = fset
		self.fdel = fdel
		self.space = space
		self.fmap = fmap
		if doc is None and fget is not None:
			doc = fget.__doc__
		self.__doc__ = doc

	@property
	def name(self):
		if self.fget:
			return self.fget.__name__
		return self.__class__.__name__

	def __set__(self, obj, value):
		if self.fset is None:
			raise AttributeError("can't set attribute")
		if value not in self.space:
			if value in self.fmap:
				value = self.fmap[value]
			else:
				raise AttributeError("can't set %s of %r: %r not in %r" %
					(self.name, obj, value, self.space))
		if self.fget(obj) == value:
			return

		self.fset(obj, value)

	def __get__(self, obj, *args):
		if obj is None:
			return self
		if self.fget is None:
			raise AttributeError("unreadable attribute")
		return self.fget(obj)

	def setter(self, fset):
		return type(self)(self.fget, fset, self.fdel, self.__doc__, self.space, self.fmap)

	def getter(self, fget):
		return type(self)(fget, self.fset, self.fdel, self.__doc__, self.space, self.fmap)

	def delete(self, fdel):
		return type(self)(fget, self.fset, self.fdel, self.__doc__, self.space, self.fmap)

	@classmethod
	def parse_arg(self, lexicon, vgdl_arg):
		return vgdl_arg.lower()

class VGDLComponent(object):
	def __init__(self, component, *args):
		self.component = component
		self.args = args

	def __call__(self):
		try:
			return self.component(*self.args)
		except TypeError, e:
			raise TypeError, "%s.%s" % (self.component.__name__, e)

class Resource(object):
	@property
	def name(self):
		return self.__class__.__name__

	def __init__(self, *args):
		self.space = set(list(range(*map(int, args[:2]))) + [int(args[:2][-1])])
		self.value = args[-1]

	def __set__(self, obj, value):
		if value not in self.space:
			print ("can't set %s of %s: %r not in %r" %
				(self.name, obj.name, value, self.space))
			return
		self.value = value

	def __get__(self, obj, *args):
		if obj is None:
			return self
		return self.value

class Inventory(object):
	@property
	def name(self):
		return self.__class__.__name__

	def __init__(self, *args):
		self.space = set(args)
		self.values = {item:0 for item in args}

	def __set__(self, obj, item):
		if item not in self.space:
			print ("can't add %s to inventory of %s: %s not in %s" %
				(item, obj.name, item, self.space))
			return
		self.values[item] += 1

	def __get__(self, obj, *args):
		# Returns dictionary of inventory. Expected that caller will be
		# 	indexing this dictionary to find the relevant value of the
		#	item in the inventory.
		if obj is None:
			return self
		return self.values

def vgdlproperty(space={}, fmap={}):
	"""
	VGDLProperty Decorator. Use this to create typed properties on a VGDLObject.
	"""
	def psetter(fget=None, fset=None, fdel=None, doc=None):
		return VGDLProperty(fget=fget, fset=fset, fdel=fdel, doc=doc, space=space, fmap=fmap)
	return psetter

def vgdlcomponent(ftype=None):
	"""
	VGDLComponent Decorator. Use this to create type components on a VGDLObject.
	"""
	def fget(self):
		components = self.get_components(ftype)
		if components:
			return components[0]
	def fset(self, new_component):
		if self.get_components(ftype):
			raise AttributeError()
		self.add(new_component)
	def csetter(fset=None, fdel=None, doc=None):
		return VGDLComponent(fget=fget, fset=fset, fdel=fdel, doc=doc, ftype=ftype)
	return csetter

class VGDLPropertySpace(object):
	def __init__(self, *args, **kwargs):
		pass

	def __contains__(self, value):
		raise NotImplementedError('Need to implement this for subclass')

	def __iter__(self):
		raise NotImplementedError("Iterating over a space makes sense, but it's different for each type.")

	def __repr__(self):
		return '<abstract VGDLPropertySpace>'

class ContinuousPropertySpace(VGDLPropertySpace):
	def __init__(self, float_range=(-float('inf'), float('inf')),
					left_inclusive=True, right_inclusive=True, dimension=1):
		'''
		float_range: [float, float], includes float('inf'), -float('inf')
		left_inclusive: bool, whether to include left bound
		right_inclusive: bool, whether to include right bound
		'''
		super(ContinuousPropertySpace, self).__init__()
		assert dimension >= 1, 'Dimension must be greater than or equal to 1'
		assert len(float_range) == 2, 'continuous space requires two values in the range'
		assert isinstance(float_range[0], Number), 'continuous space requires numbers'
		assert isinstance(float_range[1], Number), 'continuous space requires numbers'
		assert float_range[0] <= float_range[1], 'left bound must be less than or equal to right bound'

		self._l = float_range[0]
		self._r = float_range[1]
		self._ri = right_inclusive
		self._li = left_inclusive
		self.dimension = dimension

	@property
	def range(self):
		return (self._l, self._r)

	def clip(self, val):
		if self.dimension == 1:
			return min(max(val, self._l), self._r)

		raise NotImplementedError("Clipping space for multi-dimension not implemented.")

	def sample(self):
		if self.dimension == 1:
			return self._sample()

		return (self._sample() for _ in range(self.dimension))

	def _sample(self):
		return random.uniform(self._l, self._r)

	def __contains__(self, value):
		if self.dimension > 1:
			if not isinstance(value, Iterable):
				return False
			if len(value) != self.dimension:
				return False
			for v in value:
				if not self._contains(v):
					return False
			return True

		return self._contains(value)

	def _contains(self, v):
		if v >= self._l and v <= self._r:
			if v == self._l and not self._li:
				return False
			if v == self._r and not self._ri:
				return False
			return True
		return False

	def __repr__(self):
		l_bnd = ['(', '['][self._li and not self._l == -float('inf')]
		r_bnd = [')', ']'][self._ri and not self._r == float('inf')]
		return '%s%.1f... %.1f%s' % (l_bnd, self._l, self._r, r_bnd)
