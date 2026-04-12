import unittest

from vgengine import game

class GameObjectTest(unittest.TestCase):
	def setUp(self):
		self.sprite = game.graphics.RectSprite2D((10, 10))
		self.body = game.physics.Body2D(10)
		self.body2 = game.physics.Body2D(20)
		self.shape = game.physics.BoxShape2D((10, 10))
		self.controller = game.control.Controller()
		self.game_object = game.GameObject()
		self.game_object2 = game.GameObject()

	def test_constructor(self):
		new_game_object = game.GameObject(self.sprite, 
										  self.body,
										  self.shape,
										  self.controller)
		self.assertTrue(self.sprite in new_game_object.components)
		self.assertTrue(self.body in new_game_object.components)
		self.assertTrue(self.shape in new_game_object.components)
		self.assertTrue(self.controller in new_game_object.components)

	def test_components_order(self):
		self.game_object.add(self.sprite, self.body, self.controller)
		self.assertEqual(self.game_object.components[0], self.controller)
		self.assertEqual(self.game_object.components[1], self.body)
		self.assertEqual(self.game_object.components[2], self.sprite)

	def test_add_component(self):
		self.game_object._add_component(self.sprite)
		self.assertTrue(self.sprite in self.game_object.components)

	def test_add_components(self):
		self.game_object.add(self.sprite, self.body)
		self.assertTrue(self.body in self.game_object.components)
		self.assertTrue(self.sprite in self.game_object.components)

	def test_get_components(self):
		self.game_object.add(self.sprite, self.body)
		self.assertTrue(self.body in self.game_object.get_components(game.physics.Body))
		self.assertTrue(self.sprite in self.game_object.get_components(game.graphics.Sprite))

	def test_body_shape(self):
		self.game_object.add(self.body)
		self.game_object.add(self.shape)

		self.assertEqual(self.body, self.shape.body)
		self.assertTrue(self.shape in self.body.shapes)

	def test_shape_body(self):
		self.game_object.add(self.shape)
		self.game_object.add(self.body)

		self.assertEqual(self.body, self.shape.body)
		self.assertTrue(self.shape in self.body.shapes)	

	def test_move_component(self):
		self.game_object.add(self.sprite)
		self.game_object2.add(self.sprite)

		# I need to specify what actually happens here.
		self.assertFalse(self.sprite not in self.game_object.components)
		self.assertTrue(self.sprite in self.game_object2.components)

	def test_update(self):
		self.game_object.add()


if __name__ == '__main__':
	unittest.main()

		
