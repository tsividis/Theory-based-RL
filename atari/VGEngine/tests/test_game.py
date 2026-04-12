import unittest

from vgengine.systems import physics, graphics, control
from vgengine import game

class GameTest(unittest.TestCase):
	def setUp(self):
		self.scene = game.Scene(
				physics.Physics2D(),
				graphics.Graphics2D((800, 800)),
			)
		self.game_object = game.GameObject(
				physics.Body2D(10), 
				physics.BoxShape2D((10, 10)),
				graphics.RectSprite2D((10, 10)),
			)

	def test_game(self):
		self.game = game.Game(self.scene)
		# self.game.run(fps=60)

if __name__ == '__main__':
	unittest.main()