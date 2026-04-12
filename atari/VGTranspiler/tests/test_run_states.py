import unittest

from vgtranspiler.engine.scene import BasicScene
# from vgtranspiler.engine import scene, state
# from vgtranspiler.engine.vgdl_object import VGDLObject
from vgtranspiler.transpiler import VGDLTranspiler, parse_vgdl_file, parse_lvl_file
from vgtranspiler import lexicon 

# from IPython import embed

class TestBasicScene(unittest.TestCase):
	def setUp(self):
		base_vgdl = 'tests/descriptions/agent.vgdl'

		base_lvl = 'tests/descriptions/agent.lvl'
		self.game_desc = parse_vgdl_file(base_vgdl)

		self.base_desc = parse_lvl_file(base_lvl)
		# Set the scene to the same lexicon as the base scene

		# print self.test_scene.get_observable_state()
		# print self.base_scene.get_observable_state()
	def test_run_set_reset(self):
		"""
		Test the setting of the test scene every step of the base scene, 
		such that the test_scene never updates itself.
		"""
		transpiler1 = VGDLTranspiler(lexicon.new_lexicon())
		transpiler2 = VGDLTranspiler(lexicon.new_lexicon())
		transpiler1.update_lexicon(self.game_desc)
		transpiler2.update_lexicon(self.game_desc)

		base_scene = transpiler1.build_scene(self.base_desc)
		test_scene = BasicScene(transpiler2.lexicon, gravity=(0, -1000), size=(800, 800))
		test_scene.set_state(base_scene.get_state(), True)

		self.assertStatesEqual(test_scene, base_scene)
		for t in xrange(60):
			base_scene.step()
			
			test_scene.set_state(base_scene.get_state(), False)
			# If slow, is probably because we keep regenarating components - stop thaht.
			self.assertStatesEqual(test_scene, base_scene)

	def assertStatesEqual(self, scene1, scene2, message=None):
		instance_states1 = scene1.get_observable_state()['instances']
		instance_states2 = scene2.get_observable_state()['instances']
		diff1 = set(instance_states1)-set(instance_states2)
		diff2 = set(instance_states2)-set(instance_states1)
		self.assertEqual(diff1, diff2)
		for key in set(instance_states1).intersection(set(instance_states2)):
			diff1 = state.diff(instance_states1[key], instance_states2[key])
			diff2 = state.diff(instance_states2[key], instance_states1[key])
			self.assertEqual(diff1, diff2, message)


	def test_run_set_run(self):
		"""
		Test the setting of the test scene once, 
		and the runs both the base_scene and the test scene together, checking that
		their states are equal at each step.
		"""
		# Set the full state of the game.
		transpiler1 = VGDLTranspiler(lexicon.new_lexicon())
		transpiler2 = VGDLTranspiler(lexicon.new_lexicon())
		transpiler1.update_lexicon(self.game_desc)
		transpiler2.update_lexicon(self.game_desc)

		base_scene = transpiler1.build_scene(self.base_desc)
		test_scene = BasicScene(transpiler2.lexicon, gravity=(0, -1000), size=(800, 800))
		test_scene.set_state(base_scene.get_state(), True)

		self.assertStatesEqual(base_scene, test_scene, 'states not equal befor starting')

		# NOTE: Running this with display running breaks it
		for t in xrange(90):
			test_scene.step()
			base_scene.step()
			self.assertStatesEqual(base_scene, test_scene)

if __name__ == '__main__':
	unittest.main()
		