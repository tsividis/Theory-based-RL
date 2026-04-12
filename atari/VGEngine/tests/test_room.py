from vgengine import game

import unittest

class RoomTest(unittest.TestCase):
	def setUp(self):
		self.room = game.Room()
		self.scene = game.Scene()
		self.scene.add(self.room)
		self.game_object = game.GameObject()
		self.game_object2 = game.GameObject()

	def test_add_game_object(self):
		self.room._add_game_object(self.game_object)
		self.assertTrue(self.game_object in self.room.game_objects)

	def test_remove_game_object(self):
		self.room._add_game_object(self.game_object)
		self.room._remove_game_object(self.game_object)
		self.assertFalse(self.game_object in self.room.game_objects)

	def test_add(self):
		self.room.add(self.game_object, self.game_object2)
		self.assertTrue(self.game_object in self.room.game_objects)
		self.assertTrue(self.game_object2 in self.room.game_objects)

	def test_remove(self):
		self.room.add(self.game_object, self.game_object2)
		self.room.remove(self.game_object, self.game_object2)
		self.assertFalse(self.game_object in self.room.game_objects)
		self.assertFalse(self.game_object2 in self.room.game_objects)

if __name__ == '__main__':
	unittest.main()