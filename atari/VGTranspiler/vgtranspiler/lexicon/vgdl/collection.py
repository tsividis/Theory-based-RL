# A collection is different from a class 
# in the sense that it actually contains instances

class VGDLCollection(list):
	'''
	Literally a collection of instances in the actual game (such as a group 
	of floating circles on the screen). Collection structure mirrors class hierarchy.
	Collection guarantees members are of a specific class type.
	'''
	def __init__(self, name, parent=None):
		super(VGDLCollection, self).__init__()
		self._name = name
		self._parent = parent
		if self._parent != None:
			self._parent._add_child(self)
		self._children = []

	def _add_child(self, child):
		self._children.append(child)

	@property
	def parent(self):
		return self._parent

	@parent.setter
	def parent(self, new_parent):
		raise Exception("Trying to set parent of VGDLCollection. Please \
			reconsider and have a nice day!")
		print 'ABSOLUTELY NEED TO CHANGE THIS'
		self._parent = new_parent

	@property
	def name(self):
		return self._name

	def __set__(self, instance, value):
		super(VGDLCollection, self).__set__(instance, value)

	def __add__(self, obj):
		super(VGDLCollection, self).__add__(obj)
		if self._parent != None:
			self._parent.__add__(obj)

	def append(self, item):
		super(VGDLCollection, self).append(item)
		if self._parent != None:
			self._parent.append(item)

	def intersection(self, collection):
		if isinstance(collection, set):
			return collection

		return self

	def remove(self, item):
		if item not in self:
			return
		super(VGDLCollection, self).remove(item)
		if self._parent != None:
			self._parent.remove(item)
		for child in self._children:
			child.remove(item)

	@classmethod
	def parse_arg(self, lexicon, arg):
		return lexicon.collections[arg]

	def __repr__(self):
		return '{%s: %i}' % (self._name, len(self))


if __name__ == '__main__':
	a = VGDLCollection('Animal')
	c = VGDLCollection('Cat', a)
	c.append(1)
	print c
	print a
	a.remove(1)
	print c
	print a
