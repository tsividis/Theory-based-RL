import unittest
import time

from vgengine.systems import graphics

class GraphicsVisualizationTest(unittest.TestCase):

	try:
		test_image = graphics.load_image('tests/test_assets/heliose_trans.png')
	except:
		print 'must be running locally'
		test_image = graphics.load_image('test_assets/heliose_trans.png')
		

	test_sprite = graphics.Sprite2D(test_image)

	display_size = (800, 600)

	def setUp(self):
		self.graphics = graphics.Graphics2D(self.display_size)
		self.display = graphics.Graphics2D.create_display(self.display_size)
		self.graphics.camera.size = (600, 300)

		self.graphics.init()
		self.graphics.camera.background_color = (0, 0, 255)

	def update(self):
		self.graphics.update(self.display)
		self.graphics.display(self.display)
		time.sleep(.03)

	def tearDown(self):
		self.graphics.quit()

	def test_draw_sprite(self):
		"""
		should draw a sprite in the center of the display.
		"""
		self.graphics._add_sprite(self.test_sprite)
		self.update()

	def test_move_camera_right(self):
		self.graphics._add_sprite(self.test_sprite)
		for x in xrange(0, 10):
			self.graphics.camera.position = (x*20, 0)
			self.update()

	def test_move_camera_left(self):
		self.graphics._add_sprite(self.test_sprite)
		for x in xrange(0, 10):
			self.graphics.camera.position = (-x*20, 0)
			self.update()

	def test_move_camera_up(self):
		self.graphics._add_sprite(self.test_sprite)
		for y in xrange(0, 10):
			self.graphics.camera.position = (0, y*20)
			self.update()

	def test_move_camera_down(self):
		self.graphics._add_sprite(self.test_sprite)
		for y in xrange(0, 10):
			self.graphics.camera.position = (0, -y*20)
			self.update()

	def test_zoom_down_camera(self):
		self.graphics._add_sprite(self.test_sprite)
		for y in xrange(0, 10):
			self.graphics.camera.zoom(.9)
			self.update()

	def test_zoom_up_camera(self):
		self.graphics._add_sprite(self.test_sprite)
		for y in xrange(0, 10):
			self.graphics.camera.zoom(1.1)
			self.update()

if __name__ == '__main__':
	unittest.main()





		