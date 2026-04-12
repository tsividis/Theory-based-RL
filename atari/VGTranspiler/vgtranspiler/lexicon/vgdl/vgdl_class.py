class VGDLClass(object):
	"""
	Constructor for game objects. Contains a custom inheritance structure
	that guarantees inheritance works for the custom classes made in 
	VGDL descriptions.

	ARGUMENTS
	> `name`: String
	> `parent`: VGDLClass instance
	> `components`: VGDLComponent instances
	> `property`: A dictionary of 0+ vgdl property key value pairs.
	> `resources`: like properties, but custom. 
	"""
	def __init__(self, name, parent, components=[], properties={}, resources={}):
		super(VGDLClass, self).__init__()
		self.name = name
		self.parent = parent
		self.components = components
		self.properties = properties
		self.resources = resources

		# Custom inheritance structure
		if isinstance(parent, VGDLClass):
			self.obj_class = type(name, (parent.obj_class, ), self.resources)
		else:
			self.obj_class = parent

	def __get__(self, prop):
		if prop in self.properties:
			return self.properties[prop]
		if prop in self.resources:
			return self.resources[prop]

	def __set__(self, prop, value):
		raise NotImplementedError

	def __getitem__(self, prop):
		return self.__get__(prop)

	def __setitem__(self, prop, value):
		self.__set__(prop, value)

	def __call__(self, position, orientation, **properties):
		vgdl_object = self.obj_class(position, orientation, 
			*[c() for c in self.components], 
			**dict(self.properties, **properties))
		return vgdl_object

	@classmethod
	def parse_arg(self, game, vgdl_arg, instances=[]):
		return game.classes[vgdl_arg]

	def __repr__(self):
		return '<VGDLClass %s>' % self.name