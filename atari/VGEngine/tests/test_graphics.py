import unittest

from vgengine.systems import graphics

class SpriteTest(unittest.TestCase):
	try:
		test_image = graphics.load_image('tests/test_assets/heliose_trans.png')
	except:
		print 'must be running locally'
		test_image = graphics.load_image('test_assets/heliose_trans.png')
		
	def setUp(self):
		self.test_sprite_rect = graphics.RectSprite2D((10, 10))
		self.test_sprite_image = graphics.Sprite2D(self.test_image)

	def test_initial(self):
		self.assertEqual(self.test_sprite_rect.position, (0, 0))


class CameraTest(unittest.TestCase):
	def setUp(self):
		self.test_camera = graphics.Camera2D((300, 300))

	def test_camera_fit_singleton(self):
		center = graphics.RectSprite2D((10, 10))

		self.test_camera.fit([center])
		
		self.assertEqual(self.test_camera.size, (10, 10))
		self.assertEqual(self.test_camera.position, (0, 0))

	def test_camera_fit_list(self):
		left = graphics.RectSprite2D((10, 30))
		right = graphics.RectSprite2D((10, 20))
		left.position = (-10, 0)
		right.position = (10, 0)

		self.test_camera.fit([left, right])

		self.assertEqual(self.test_camera.size, (30, 30))
		self.assertEqual(self.test_camera.position, (0, 0))

	def test_camera_fit_multi_shape(self):
		platform = graphics.RectSprite2D((100, 10))
		box = graphics.RectSprite2D((10, 10))
		platform.position = (0, 0)
		box.position = (0, 50)
		
		self.test_camera.fit([platform, box])

		self.assertEqual(self.test_camera.size, (100, 60))
		self.assertEqual(self.test_camera.position, (0, 25))

	def test_camera_fit_offset(self):
		offset = graphics.RectSprite2D((10, 10))
		offset.position = (5, 5)

		self.test_camera.fit([offset])

		self.assertEqual(self.test_camera.size, (10, 10))
		self.assertEqual(self.test_camera.position, (5, 5))

	def test_camera_zoom_up(self):
		self.test_camera.zoom(2)
		self.assertEqual(self.test_camera.size, (600, 600))
		self.assertEqual(self.test_camera.position, (0, 0))

	def test_camera_zoom_down(self):
		self.test_camera.zoom(.5)
		self.test_camera.position = (-10, 10)
		self.assertEqual(self.test_camera.size, (150, 150))
		self.assertEqual(self.test_camera.position, (-10, 10))

	def test_camera_change_size(self):
		self.test_camera.size = (600, 600)

		self.assertEqual(self.test_camera.size, (600, 600))
		self.assertEqual(self.test_camera.position, (0, 0))

	def test_camear_move(self):
		self.test_camera.position = (-10, -10)
		self.test_camera.size = (600, 600)

		self.assertEqual(self.test_camera.size, (600, 600))
		self.assertEqual(self.test_camera.position, (-10, -10))

class GraphicsAddComponents(unittest.TestCase):
	test_sprite = graphics.RectSprite2D((10, 10))
	test_camera = graphics.Camera2D((300, 300))
	def setUp(self):
		# clear the graphics every time
		self.graphics = graphics.Graphics2D((300, 300))

	def test_add(self):
		self.graphics.add(self.test_sprite, self.test_camera)
		self.assertTrue(self.test_camera in self.graphics.components)
		self.assertTrue(self.test_sprite in self.graphics.components)
	def test_add_sprite_helper(self):
		self.graphics._add_sprite(self.test_sprite)
		self.assertTrue(self.test_sprite in self.graphics.sprites, 
			'''test sprite should be contained in the graphics sprites set''')

	def test_add_camera_helper(self):
		self.graphics._add_camera(self.test_camera)
		self.assertTrue(self.test_camera in self.graphics.cameras, 
			'''test camera should be contained in the graphic's camera set''')

	def test_add_both_components_helper(self):
		self.graphics._add_camera(self.test_camera)
		self.graphics._add_sprite(self.test_sprite)
		self.assertTrue(self.test_camera in self.graphics.components, 
			'''test camera should be in the graphic's components set''')
		self.assertTrue(self.test_sprite in self.graphics.components, 
			'''test camera should be in the graphic's components set''')

class GraphicsRemoveComponents(unittest.TestCase):
	test_sprites = [graphics.RectSprite2D((10, 10)) for x in xrange(2)]
	test_cameras = [graphics.Camera2D((300, 300)) for x in xrange(2)]

	def setUp(self):
		self.graphics = graphics.Graphics2D((300, 300))
		for camera in self.test_cameras:
			self.graphics._add_camera(camera)
		for sprite in self.test_sprites:
			self.graphics._add_sprite(sprite)

	def test_remove_sprite_one(self):
		self.graphics._remove_sprite(self.test_sprites[0])
		self.assertFalse(self.test_sprites[0] in self.graphics.sprites)

	def test_remove_camera_one(self):
		self.graphics._remove_camera(self.test_cameras[0])
		self.assertFalse(self.test_cameras[0] in self.graphics.cameras)

class GraphicsUseCamera(unittest.TestCase):
	test_camera = graphics.Camera2D((300, 300))
	def setUp(self):

		self.graphics = graphics.Graphics2D((300, 300))

	def test_use_camera_reference(self):
		self.graphics._add_camera(self.test_camera)
		self.graphics.camera = self.test_camera

		self.assertEqual(self.graphics.camera, self.test_camera)

	def test_use_camera_ID(self):
		self.graphics

from pygame import Rect	
class GraphicsUpdateFit(unittest.TestCase):

	def setUp(self):
		self.graphics = graphics.Graphics2D
		self.camera = graphics.Camera2D
		self.rect = Rect((0, 0), (600, 600))

	def test_update_size_equal(self):
		self.camera.size = (600, 600)

		fit_rect =  self.graphics.get_fit_rect(self.camera, self.rect)
		position, size = fit_rect.topleft, fit_rect.size
		self.assertEqual(position, (0, 0))
		self.assertEqual(size, (600, 600))

	def test_update_size_scaled(self):
		self.camera.size = (1200, 1200)

		fit_rect =  self.graphics.get_fit_rect(self.camera, self.rect)
		position, size = fit_rect.topleft, fit_rect.size
		self.assertEqual(position, (0, 0))
		self.assertEqual(size, (600, 600))


	def test_update_size_horizontal(self):
		self.camera.size = (1200, 600)
		
		fit_rect =  self.graphics.get_fit_rect(self.camera, self.rect)
		position, size = fit_rect.topleft, fit_rect.size
		self.assertEqual(position, (0, 150))
		self.assertEqual(size, (600, 300))
		

	def test_update_size_vertical(self):
		self.camera.size = (600, 1200)
		fit_rect = self.graphics.get_fit_rect(self.camera, self.rect)
		position, size = fit_rect.topleft, fit_rect.size
		self.assertEqual(position, (150, 0))
		self.assertEqual(size, (300, 600))	

if __name__ == '__main__':
	unittest.main()