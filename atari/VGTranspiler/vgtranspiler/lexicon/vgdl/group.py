class VGDLGroup(object):
	def __init__(self, name, property_values, components):
		self._name = name
		self._props = property_values.copy()
		self._comps = components.copy()

	def contains_instance(self, instance):
		contains_instance = False
		for prop, value in self._props.items():
			if value == getattr(instance, prop):
				contains_instance = True 
			else:
				return False
		# for comp, value in self._comps.items():
		# 	comp = lexicon.components[comp]
			# print comp.get(instance)
			# print instance
			# print comp, value
		return contains_instance


	@property
	def name(self):
		return self._name

	@property
	def property_values(self):
		return self._props.copy()

	@classmethod
	def parse_arg(self, game, vgdl_arg, instances=[]):
		return game.groups[vgdl_args]