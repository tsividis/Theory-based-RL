"""Script to play atari games and record state-action histories.
"""

from absl import app
from absl import flags

from atari_py import ALEInterface

import pygame
import pygame_gui
import random
import pickle
import os

import numpy as np

from decoders import decoders
from constants import key_action

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "game",
    None,
    "Name of the game, look through the roms folder to find names of games.",
)
flags.DEFINE_string("record", None, "If provided, record to this filepath.")
flags.DEFINE_integer("max_steps", None, "Max number of steps for the player.")
flags.DEFINE_integer("seed", 1337, "Random seed for the emulation.")

flags.mark_flag_as_required("game")


class AtariPlayer(object):
    """Simple class to interface with Atari games using a keyboard using pygame.
    """

    def __init__(self, rom_filename, seed=1337, record=None):
        self.paused = False
        self.name = os.path.split(rom_filename)[-1].split(".")[0]
        self.recorded_states = []
        self.record = record

        self.ale = ALEInterface()
        self.ale.setInt("random_seed", seed)
        self.ale.setBool("display_screen", False)
        self.ale.setBool("sound", False)
        self.ale.loadROM(rom_filename)

        if self.name in decoders:
            self.decoder = decoders[self.name](self.ale)

        (screen_width, screen_height) = self.ale.getScreenDims()
        self.width = screen_width * 2
        self.height = screen_height * 2

        self.legal_actions = self.ale.getLegalActionSet()

        pygame.init()
        self.screen = pygame.display.set_mode((self.width * 2 + 100, self.height))
        pygame.display.set_caption("Atari: %s" % rom_filename)

        self.gui_surface = pygame.Surface((self.width * 2 + 100, self.height))
        self.gui_surface.fill((0, 0, 0))
        self.gui_manager = pygame_gui.UIManager((self.width * 2 + 100, self.height))
        self.gui_setup()

        self.clock = pygame.time.Clock()

    def gui_setup(self):
        ram_size = self.ale.getRAMSize()

        self.ram_buttons = [0] * ram_size

        index = 0
        for x in range(8):
            for y in range(16):
                self.ram_buttons[index] = pygame_gui.elements.UIButton(
                    relative_rect=pygame.Rect((self.width + x * 41, y * 21), (40, 20)),
                    text="0",
                    manager=self.gui_manager,
                )

                index += 1

    def update_ram_view(self):
        ram = self.ale.getRAM()

        for i, ram_value in enumerate(ram):
            self.ram_buttons[i].set_text(str(ram_value))

    def process_recorder(self):
        state_action = self.decoder.decode(self.ale.getRAM())

        if not self.record:
            return

        self.recorded_states.append(state_action)

    def quit(self):
        if self.record:
            with open(self.record, "wb") as f:
                pickle.dump(self.recorded_states, f)
            logging.info("Recorded file written to %s" % (self.record))

        exit()

    def draw_pause(self):
        self.screen.fill((255, 255, 255), rect=(10, 10, 10, 30))
        self.screen.fill((255, 255, 255), rect=(25, 10, 10, 30))

    def step(self):
        time_delta = self.clock.tick(60) / 1000.0
        self.gui_manager.update(time_delta)

        keys = 0
        pressed = pygame.key.get_pressed()
        keys |= pressed[pygame.K_UP]
        keys |= pressed[pygame.K_DOWN] << 1
        keys |= pressed[pygame.K_LEFT] << 2
        keys |= pressed[pygame.K_RIGHT] << 3
        keys |= pressed[pygame.K_z] << 4
        a = key_action[keys]

        if not self.paused:
            reward = self.ale.act(a)

        self.update_ram_view()
        self.process_recorder()

        img = self.ale.getScreenRGB2()
        surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        surf = pygame.transform.scale2x(surf)

        self.gui_manager.draw_ui(self.gui_surface)

        self.screen.blit(self.gui_surface, (0, 0))
        self.screen.blit(surf, (0, 0))

        if self.paused:
            self.draw_pause()

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()

            if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.paused = not self.paused

            self.gui_manager.process_events(event)

        if pressed[pygame.K_q] or pressed[pygame.K_ESCAPE]:
            self.quit()


def main(argv):
    # Assume full rom path is provided if there is an extention.
    if "." in FLAGS.game_name:
        rom_filename = FLAGS.game_name
    else:
        rom_filename = os.path.join("roms", FLAGS.game_name + ".bin")

    game = AtariPlayer(rom_filename, FLAGS.seed, record=FLAGS.record)

    steps = 0

    while True:
        game.step()

        steps += 1
        if FLAGS.max_steps and steps > FLAGS.max_steps():
            game.quit()


if __name__ == "__main__":
    app.run(main)
