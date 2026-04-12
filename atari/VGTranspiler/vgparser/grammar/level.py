
class LevelData(object):
	'''
	Stores names, aliases, and locations of objects in a game.
	'''
	def __init__(self, header, instances):
		self.props = header
		self.instances = instances

	def toJSON(self):
		json = self.__dict__
		json['props'] = self.props
		json['instances'] = [i.toJSON() for i in self.instances]
		return json

	def __str__(self):
		return "%r" % self.__dict__
		

class VGDLObjectData(object):
	def __init__(self, name, position, orientation, alias=None, **kwargs):
		self.alias = alias
		self.class_name = name
		self.position = position
		self.orientation = orientation
		self.props = kwargs

	def toJSON(self):
		return self.__dict__

	def __repr__(self):
		return '<%s VGDLObject>' % (self.class_name)
