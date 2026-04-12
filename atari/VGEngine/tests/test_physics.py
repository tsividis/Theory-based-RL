import unittest

from vgengine.systems import physics

class PhysicsTest(unittest.TestCase):

	def setUp(self):
		self.physics = physics.Physics2D()
		self.body = physics.Body2D(10)
		self.shape = physics.BoxShape2D((10, 10))

	def test_add(self):
		self.shape.body = self.body
		self.physics.add(self.body, self.shape)

		self.assertTrue(self.body in self.physics.components)
		self.assertTrue(self.shape in self.physics.components)

class BodyTest(unittest.TestCase):

	def setUp(self):
		self.gravity = (0, -10)
		self.steps = 30
		self.fps = self.steps

		self.physics = physics.Physics2D()
		self.test_body = physics.Body2D(10)
		self.test_kinematic = physics.KinematicBody2D()
		self.test_static = physics.StaticBody2D()

		self.physics.add(self.test_body)
		self.physics.init()

	def update(self, fps):
		for x in xrange(self.steps):
			self.physics.update(fps=fps)

	def tearDown(self):
		self.physics.quit()

	def test_gravity(self):

		
		self.test_body.gravity = self.gravity
		self.update(fps=self.fps)

		# Should improve.
		self.assertEqual(self.test_body.angle, 0, 
			"should not have rotated.")
		self.assertEqual(self.test_body.velocity, self.gravity)

	def test_gravity_space(self):
		self.physics.space.gravity = self.gravity

		self.update(fps=self.fps)
		# Should improve.
		self.assertEqual(self.test_body.angle, 0, 
			"should not have rotated.")
		self.assertEqual(self.test_body.velocity, self.gravity)

	def test_gravity_override(self):
		
		self.physics.space.gravity = self.gravity
		self.test_body.gravity = (0, 0)

		self.update(fps=self.fps)
		# Should improve.
		self.assertEqual(self.test_body.angle, 0, 
			"should not have rotated.")
		self.assertEqual(self.test_body.velocity, (0, 0))

	def test_dynamic(self):
		self.assertEqual(self.test_body.body_type, self.test_body.DYNAMIC, 
			'Should default to dynamic body')

	def test_kinematic(self):
		self.assertEqual(self.test_kinematic.body_type, self.test_kinematic.KINEMATIC,
			'Should be a kinematic body')

	def test_static(self):
		self.assertEqual(self.test_static.body_type, self.test_static.STATIC, 
			'Should be a static body')

class ShapeTest(unittest.TestCase):
	def setUp(self):
		self.physics = physics.Physics2D()
		self.test_body = physics.Body2D(10)
		self.test_shape = physics.BoxShape2D((10, 10))
		self.test_shape.body = self.test_body

	def test_collisions(self):
		body = physics.Body2D(10)
		shape = physics.BoxShape2D((10, 10))
		shape.body = body

		self.physics.add(self.test_body, body)

		for x in xrange(10):
			self.physics.update(10)

class GridSpaceTest(unittest.TestCase):
	def setUp(self):
		self.space = physics.Space2DGrid()
		self.bodies = [physics.Body2DGrid() for i in xrange(3)]

	def test_add(self):
		self.space.add(self.bodies[0])
		self.assertTrue(self.bodies[0] in self.space.bodies)

	def test_remove(self):
		self.space.add(self.bodies[0])
		self.space.remove(self.bodies[0])

		self.assertFalse(self.bodies[0] in self.space.bodies)

	def test_move_by_body(self):
		self.space.add(self.bodies[0])
		self.bodies[0].position = (1, 0)
		self.assertEqual(self.bodies[0].position, (1, 0))

	def test_add_remove(self):
		self.space.add(*self.bodies)
		self.assertTrue(all([body in self.space.bodies for body in self.bodies]))

		self.space.remove(*self.bodies)
		self.assertTrue(all([body not in self.space.bodies for body in self.bodies]))

	def test_move(self):
		pass
		

class GridPhysicsTest(unittest.TestCase):
	def setUp(self):
		self.physics = physics.Physics2DGrid()
		self.body = physics.Body2DGrid()

	def test_add_remove(self):
		self.physics.add(self.body)
		self.assertTrue(self.body in self.physics.components)

		self.physics.remove(self.body)
		self.assertFalse(self.body in self.physics.components)

if __name__ == '__main__':
	unittest.main()

	
