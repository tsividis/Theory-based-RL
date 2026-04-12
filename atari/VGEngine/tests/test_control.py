import unittest
from vgengine.systems import control
from vgengine import game

class TestController(control.Controller):
	A = 1
	B = 2
	X = 3
	Y = 4
	def __init__(self):
		super(TestController, self).__init__()
		self.inputs = {
			self.A: False,
			self.B: False,
			self.X: False,
			self.Y: False
		}

def action(go):
	print 'hello'


class ControllerTest(unittest.TestCase):

	def test_controller_component(self):
		keyboard = control.Controller()
		go = game.GameObject()
		go.add(keyboard)
		self.assertTrue(keyboard in go.get_components(control.Controller))
		go2 = game.GameObject()
		go2.add(keyboard)
		self.assertTrue(keyboard in go.get_components(control.Controller))
		self.assertTrue(keyboard in go.get_components(control.Controller))

class ActionSetTest(unittest.TestCase):
	def setUp(self):
		self.controller = TestController()
		mapping = {(TestController.A, TestController.B): action}
		self.actionset = control.ActionSet(mapping)
		self.go = game.GameObject()
		self.go.add(self.actionset)
		self.go.add(self.controller)		

	def test_actionset_actions(self):
		def action(go):
			print 'hello'
		self.controller.press(TestController.A)
		self.controller.press(TestController.B)
		self.actionset.update()


class TimerTest(unittest.TestCase):
	def test_timer(self):
		pass


if __name__ == '__main__':
	print control.Controller()