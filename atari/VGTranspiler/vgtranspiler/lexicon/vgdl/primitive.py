class Value(object):
	@classmethod
	def parse_arg(self, lexicon, vgdl_arg):
		return vgdl_arg
			
class Vector(Value):
	pass

class Number(Value):
	pass

class String(Value):
	pass

	

class Operator(object):
	_mapping = {
			'eq': lambda x, y: x == y,
			'ne': lambda x, y: x != y,
			'lt': lambda x, y: x <  y,
			'le': lambda x, y: x <= y,
			'ge': lambda x, y: x >= y,
			'gt': lambda x, y: x >  y,
			}
	def __init__(self, name, op):
		self.name = name
		self.op = op

	@classmethod
	def parse_arg(self, lexicon, vgdl_arg):
		return self._mapping[vgdl_arg]

	def __repr__(self):
		return self.name