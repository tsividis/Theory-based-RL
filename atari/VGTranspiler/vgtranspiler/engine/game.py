from vgengine.game import Game
from vgengine.game import graphics
from IPython import embed

class BasicGame(Game):

	def __init__(self, *scenes):
		super(BasicGame, self).__init__(*scenes)
		self.agent = None


	def run(self, resolution=(0, 0), fps=60, flags=0, depth=0, headless=False, record=None, **kwargs):
		display = None if headless else graphics.Graphics2D.create_display(resolution=resolution, flags=flags, depth=depth)
		self.fps = fps
		self.scene.fps = fps
		super(BasicGame, self).run(display=display, fps=fps, flags=flags, depth=depth, record=record, **kwargs)


	def embed_agent_in_game(self, agent):
		print "adding", agent
		self.agent = agent
		self.agent.true_scene = self.scene
		in_game_EMPA_controller = self.get_EMPAgent()
		if in_game_EMPA_controller:
			in_game_EMPA_controller.EMPA = self.agent
			self.agent.in_game_controller = in_game_EMPA_controller


	def on_update(self):
		self.scene.graphics.set_caption("FPS: %.2f" % (self.scene.graphics.clock.get_fps()))


	def get_EMPAgent(self):
		"""Get IWAgent from scene."""
		for _controller in list(self.scene.control.controllers):
			if hasattr(_controller,'name') and _controller.name=='EMPA':
				return _controller
		return None


	def __repr__(self):
		return "<BasicGame>"
