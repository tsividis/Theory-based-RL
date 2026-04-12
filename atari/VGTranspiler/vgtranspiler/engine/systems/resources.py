from cbd.component import ComponentABC as _ComponentABC
from cbd.system import SystemABC as _SystemABC
from cbd.event import Event

class _ResourceComponent(_ComponentABC):
	_name = 'resource_copmonent'

class Resources(_SystemABC):
	_name = 'resources'
	_component_type = _ResourceComponent
	def __init__(self):
		super(Resources, self).__init__()

class Resource(_ResourceComponent):
	"""
	A container for a game object resource.

	Resources have a max, min, and default value 
	for which the value of the resource can be at.

	The max and min cap the value 
	regardless of what's added to it.

	The default of a resource is the value
	that a resource starts out as on 
	creation/initialization.

	defaults to >
		min = 0, max = 100, default = 100
	"""
	_name = 'resource'
	def __init__(self, name, *args):
		minimum = 0
		maximum = 100
		default = maximum
		if len(args):
			if len(args) > 1:
				minimum = args[0]
				maximum = args[1]
				if len(args) > 2:
					default = args[2]
				else: 
					default = maximum
			else:
				maximum = args[0]
				default = maximum

		assert minimum<default<=maximum, ('Not True:',minimum,'<',default,'<=',maximum)
		self._min = minimum
		self._max = maximum
		self._default = default
		self._value = default
		self._name = name
		
	@property
	def name(self):
		return self._name

	@property
	def min(self):
		return self._min

	@property
	def max(self):
		return self._max

	@property
	def default(self):
		return self._default


	@property
	def value(self):
		return self._value

	@value.setter
	def value(self, new_value):
		"""
		Might be useful to send a "value changed" event?
		"""
		if self.system:
			Event(self.system, 'resource_change', **{'resource': self}).trigger()
		self._value = min(max(new_value, self.min), self.max)

	def __str__(self):
		return '<%s: value=%i>' % (self.name, self.value)

class Timer(_ResourceComponent):
	"""
	A timer can be started, stopped, and reset.
	Triggers an event when it reaches 0.
	"""
	_name = 'timer'
	def __init__(self, time_in_seconds):
		self._init_time = time_in_seconds
		self._time = time_in_seconds
	def start(self):
		"""
		Starts the timer at its current time.
		"""
		raise NotImplementedError

	def stop(self):
		"""
		Stops the timer at its current time.
		"""
		raise NotImplementedError

	def reset(self):
		"""
		Resets the timer's current time to init_time
		"""
		raise NotImplementedError

	def update(self):
		raise NotImplementedError

	@property
	def time(self):
		return self._time

	@property
	def init_time(self):
		return self._init_time

if __name__ == '__main__':
	resource = Resource('health', 100)
	print resource