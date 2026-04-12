"""
NOTE: Is this used anywehere?
"""

class StateObject(dict):
	def __getitem__(self, name):
		if name not in self:
			return None
		return super(StateObject, self).__getitem__(name)

	def __getattr__(self, name):
		return self.__getitem__(name)

	def __setattr__(self, name, val):
		self.__setitem__(name, val)

	def __delattr__(self, name):
		self.__delitem__(name)


# NOTE: moved to helpers.
def diff(so1, so2):
	if not isinstance(so2, StateObject) and not isinstance(so2, dict):
		return so1
	diff_dict = {k : so1[k] for k in set(so1) - set(so2)}
	for k in set(so2).intersection(set(so1)):
		if so1[k] != so2[k]:
			diff_dict[k] = diff(so1[k], so2[k])
	return diff_dict


if __name__ == '__main__':
	state_obj = StateObject()

	state_obj.x = 1
	so = StateObject()
	so.x = 1
	print so.x
	print so.y
	print so
	print so == state_obj
	so.z = {'a': 1, 'b': 2}
	do = {'x': 2, 'y': 2, 'z': {'a': 1, 'c': {'d': 2}}}
	print do == so
	# print state_obj

	print StateObject.diff(so, do)
	print StateObject.diff(do, so)