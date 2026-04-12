import tkFileDialog
import cPickle as pickle
import pprint
from matplotlib import cm
import json
import numpy as np
import os
import argparse
from make_movie import display_state, mod_display_state
from absl import app
from absl import flags
from inference.theory import Theory
from inference.load_theory import generate_class_name, float2rgb
from vgtranspiler.engine.game import BasicGame, graphics
from tkinter import *
from PIL import Image, ImageTk
import time
from IPython import embed

from absl import app
from absl import flags
from absl import logging
FLAGS = flags.FLAGS


SIZE_DILATION = 3

window_exceptions = {
    # HACK(GENERAL: Hard coding - Screen size)
    'Carnival': (FLAGS.game_height + 40, FLAGS.game_width)
}

# TODO: Turn into default dict
from collections import defaultdict
#
CLASS_MAP = {
    "Carnival": defaultdict(lambda: "Unknown"),
    "SpaceInvaders": defaultdict(lambda: "Unknown")
}

spaceinvaders = {
        "-2":"Vertical_EOS",
        "-1":"Horizontal_EOS",
        "0": "Alien_5",
        "1": "Alien_6",
        "2": "Score_R",
        "9": "Score_L",
        "3": "Alien_4",
        "4": "Alien_3",
        "5": "Alien_1-2",
        "5": "Small_block",
        "7": "Agent",
        "10":"Bullet",
        "11": "Base",
        "12": "Bullet-2",
}

carnival = {
        "-2":"Vertical_EOS",
        "-1":"Horizontal_EOS",
        "0": "Bunny",
        "1": "Score",
        "2": "Long_horizontal_line",
        "3": "Duck",
        "4": "Bear",
        "5": "Box",
        "6": "Agent",
        "8": "Block_below_wheel & Bullet-2",
        "10":"Wheel",
        "11":"Bullet",
        "12":"Small_block",
        "13":"Toy_piece"
}

for class_id, class_name in spaceinvaders.iteritems():
    CLASS_MAP["SpaceInvaders"][class_id] = class_name

for class_id, class_name in carnival.iteritems():
    CLASS_MAP["Carnival"][class_id] = class_name

# Here, we are creating our class, Window, and inheriting from the Frame
# class. Frame is a
# class from the tkinter module. (see Lib/tkinter/__init__)
class Window(Frame):

    # Define settings upon initialization. Here you can specify
    def __init__(self, master=None, game_name=None):

        # parameters that you want to send through the Frame class.
        Frame.__init__(self, master)

        #reference to the master widget, which is the tk window
        self.master = master

        self.window_timestep = 0
        self.image_folder = None
        self.th = None
        self.game_name = game_name
        # HACK(GENERAL: Hard coding - Screen size)
        self.game_height = 210
        self.game_width = 160
        if game_name in window_exceptions:
            self.game_height = window_exceptions[game_name][0]
            self.game_width = window_exceptions[game_name][1]

        #with that, we want to then run init_window, which doesn't yet exist
        self.init_window()


    #Creation of init_window
    def init_window(self):

        # changing the title of our master widget
        self.master.title("GUI")

        # allowing the widget to take the full space of the root window
        self.pack(fill=BOTH, expand=1)

        gameFolderButton = Button(self, text="Choose Game Folder",command=self.choose_game_folder)

        # creating button instances
        imageFolderButton = Button(self, text="Choose Image Folder",command=self.choose_image_folder)

        eventsFileButton = Button(self, text="Choose Events File",command=self.choose_events_file)

        nextTimestepButton = Button(self, text="->",command=lambda: self.set_imagined_state(self.window_timestep+1))

        previousTimestepButton = Button(self, text="<-",command=lambda: self.set_imagined_state(self.window_timestep-1))
        # HACK(GENERAL: Hard coding - Screen size)
        previousTimestepButton.place(x=160, y=120)
        nextTimestepButton.place(x=260, y=120)


        toggleViewButton = Button(
            self, text="Toggle object view", command=self.toggle_object_view)

        self.canv = Canvas(self, width=SIZE_DILATION* \
                           self.game_width, height=SIZE_DILATION*self.game_height, bg='green')
        self.old_image = self.canv.create_image(0, 0, anchor=NW)
        self.current_obj = None
        self.obj_id = None
        self.obj_id_cntr = 0

        self.object_view = StringVar()
        self.object_view.set('Current Object View: classes')
        self.object_view_label = Label(self, textvariable=self.object_view, wraplength=300)
        self.object_view_label.place(x=0, y=90)
        self.object_view_key = 4
        self.object_views = {0:'classes', 1:'persistent_objects', 2:'instances', 3: 'interpolated_trajectory', 4: 'interpolated_and_extrapolated_trajectory'}

        self.v = StringVar()
        self.frame = Frame(self, width=600, height=700)
        self.frame.place(x=480, y=150)
        self.label = Label(self.frame, textvariable=self.v, wraplength=600)
        self.label.pack()

        self.rules_frame = Frame(self, width=600, height=300)
        self.rules_frame.place(x=480, y=400)

        self.obj_entry = Entry(self)
        self.obj_entry.place(x=800,y=0)
        self.entry_button = Button(self, text="GET OBJECT",command=self.enter_obj)
        self.entry_button.place(x=1000,y=0)
        self.entry_button = Button(
            self, text="GET SPRITES", command=self.get_object_sprites)
        self.entry_button.place(x=1100, y=0)

        self.object_info = StringVar()
        self.object_info_frame = Frame(self, width=300, height=100)
        self.object_info_frame.place(x=800, y=120)
        self.object_info_label = Label(self.object_info_frame,
                           textvariable=self.object_info, wraplength=300)
        self.object_info_label.pack()

        self.time_entry = Entry(self)
        self.time_entry.place(x=800, y=30)
        self.time_entry_button = Button(self, text="GET TIMESTEP", command=self.enter_time)
        self.time_entry_button.place(x=1000, y=30)

        self.class_entry = Entry(self)
        self.class_entry.place(x=800, y=60)
        self.class_entry_button = Button(self, text="GET CLASS", command=self.enter_class)
        self.class_entry_button.place(x=1000, y=60)

        self.wipe_slate_button = Button(self, text="WIPE SLATE", command=lambda: self.set_imagined_state(0))
        self.wipe_slate_button.place(x=1350, y=0)

        self.inspect_objects_button = Button(self, text="TERMINAL", command=self.load_terminal)
        self.inspect_objects_button.place(x=1350, y=30)

        self.next_imagined_state_button = Button(
            self, text="->", command=self.next_imagined_state)
        self.next_imagined_state_button.place(x=1200, y=120)

        self.obj_canv = Canvas(
            self, width=SIZE_DILATION*self.game_width, height=SIZE_DILATION*self.game_height, bg='blue')
        self.obj_old_image = self.obj_canv.create_image(0, 0, anchor=NW)
        self.obj_canv.place(x=950, y=150)

        # placing the button on my window
        # gameFolderButton.grid(row=0, column=0, sticky=W)
        # imageFolderButton.grid(row=0, column=1, sticky=W)
        # eventsFileButton.grid(row=0, column=2, sticky=W)

        toggleViewButton.grid(row=2, column=0, sticky=W)

        self.canv.place(x=0, y=150)
        self.load_default_folder()
        self.update_state_positions()

        self.set_imagined_state(0)

        self.update_view()

    def client_exit(self):
        exit()

    def load_default_folder(self):
        game_timesteps_burn = "{}_{}_{}".format(
            FLAGS.game_name, FLAGS.num_timesteps, FLAGS.class_burn
        )

        if self.game_name != None:

            try:
                perception_dir = 'perception/tmp/{}'.format(self.game_name)
                inference_dir = 'inference/tmp/{}'.format(self.game_name)

                self.image_folder = perception_dir
                self.th = pickle.load( open( inference_dir + '/th/th_{}.p'.format(game_timesteps_burn), "rb" ) )
                self.build_rules_buttons()

                self.trajectory, self.number_to_image = pickle.load( open( perception_dir + '/trajectory/trajectory_{}.p'.format(game_timesteps_burn), "rb" ) )
                self.hashes_to_sprites = pickle.load( open (perception_dir + '/hashes_to_sprites/hashes_to_sprites_{}.p'.format(game_timesteps_burn), 'rb'))

                self.all_views = pickle.load(open(perception_dir + '/all_views/all_views_{}.p'.format(game_timesteps_burn), 'rb'))

                cwd = os.getcwd()
                # learned_model_file = '{}/inference/learned_models/{}.p'.format(cwd, self.game_name)
                learned_model_file = "/learned_models/game_desc_{}.p".format(game_timesteps_burn)
                game_desc = pickle.load(open(inference_dir + learned_model_file, 'r'))


                sah_file = '/interpolated_and_extrapolated_sah/interpolated_and_extrapolated_sah_{}.p'.format(game_timesteps_burn)
                self.sah = pickle.load(open(inference_dir + sah_file, 'r'))

                self.theory = Theory(base_desc_filename="examples/blank/blank.vgdl")
                self.theory.game_desc = game_desc
                self.theory._scene = None  # Required to re-initialization of scene.
                state, _ = self.sah[0]
                self.theory.scene.set_state(state, planner_state=False, create_mode=True)
                self.theory_scene = self.theory.scene
                self.game = BasicGame()

            except:
                print "failed to load sah/theory"
                embed()
                pass

            self.update_view()


    def choose_game_folder(self):
        filename = tkFileDialog.askdirectory()
        self.image_folder = filename
        self.th = pickle.load( open( filename + '/th.p', "rb" ) )
        self.trajectory, self.number_to_image = pickle.load( open( filename + '/trajectory.p', "rb" ) )
        self.update_view()
        logging.info(filename)

    def choose_image_folder(self):
        filename = tkFileDialog.askdirectory()
        self.image_folder = filename
        self.update_view()
        logging.info(filename)

    def choose_events_file(self):
        filename = tkFileDialog.askopenfilename()
        th = pickle.load( open( filename, "rb" ) )
        self.th = th
        self.update_view()
        logging.info(filename)

    def set_timestep(self, timestep):
        # logging.info('SETTING TIMESTEP: {}'.format(timestep))
        self.window_timestep = timestep
        self.update_view()
        # logging.info('FINISHED SETTING TIMESTEP: {}'.format(timestep))

    def wipe_slate(self):
        img = np.zeros([SIZE_DILATION*self.game_width,SIZE_DILATION*self.game_height])
        img = np.kron(img, np.ones((3,3)))
        self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
        self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
        self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)

    def load_terminal(self):
        print "in load terminal"
        embed()

    def toggle_object_view(self):
        self.object_view_key += 1
        self.update_view_image()

    def update_view(self):
        self.update_view_image()
        self.update_view_text()

    def update_view_image(self):
        if self.image_folder == None:
            return
        self.object_view.set('Current Object View: ' + self.object_views[self.object_view_key % 5])
        image_path = self.image_folder + '/{}/{}_{}.png'.format(self.object_views[self.object_view_key % 5], self.game_name, self.window_timestep)
        # image_path = '/Users/BhavikNagda/Desktop/UROP Work/VGTranspiler/perception/tmp/SpaceInvaders_{}.png'.format(15)
        # logging.info(image_path)
        self.image = Image.open(image_path).resize(
            (SIZE_DILATION*self.game_width, SIZE_DILATION*self.game_height))
        self.img = ImageTk.PhotoImage(self.image)  # PIL solution
        self.canv.itemconfig(self.old_image, image=self.img)

    def update_view_text(self):
        if self.th == None:
            quote = 'TIMESTEP:{}'.format(self.window_timestep)
        else:
            quote = self.get_text_from_th()
        self.v.set(quote)

    def get_text_from_th(self):
        conditions = self.th.timestep_to_conditions[self.window_timestep]
        effects = self.th.timestep_to_effects[self.window_timestep]

        text = 'TIMESTEP: {}\n\n'.format(self.window_timestep)
        text += 'CONDITIONS:\n'
        for c in conditions:
            text += '{}\n'.format(c.event())
        text += '\nEFFECTS:\n'
        for e in effects:
            text += '{}\n'.format(e.event())
        return text


    def get_timestep_with_classes(self, ids):
        ## Don't call this function on the assumption that
        ## some classes that appear in a rule will ever appear together
        ## in a timestep. Since we allow for some time lag between cause and effect, it's an incorrect assumption.
        for timestep in range(len(self.trajectory)):
            shifted_timestep = (timestep + self.window_timestep) % len(self.trajectory)
            if ids.issubset(set(map(lambda obj: obj['class_name'], self.trajectory[shifted_timestep].values()))):
                return shifted_timestep

    def get_timestep_with_objects(self, ids):
        ## Don't call this function on the assumption that
        ## some objects that appear in a rule will ever appear together
        ## in a timestep. Since we allow for some time lag between cause and effect, it's an incorrect assumption.
        if self.window_timestep is None:
            self.window_timestep = 0
        for timestep in range(len(self.trajectory)):
            shifted_timestep = (timestep + self.window_timestep) % len(self.trajectory)
            if ids.issubset(set(self.trajectory[shifted_timestep].keys())):
                print shifted_timestep
                return shifted_timestep


    def get_next_timestep_from_rule(self, rule):
        timesteps = rule.timesteps_where_rule_should_apply
        if self.window_timestep in timesteps:
            next_index = timesteps.index(self.window_timestep) + 1
            timestep = timesteps[next_index % len(timesteps)]
        else:
            timestep = timesteps[0]
        return timestep

    def build_rules_buttons(self):
        def view_rule(i):
            rule = self.th.learned_rules[i]
            rule_object_ids, rule_class_ids = rule.get_associated_objects()
            # timestep = self.get_timestep_with_objects(rule_object_ids)
            timestep = self.get_next_timestep_from_rule(rule)

            enter_obj_input = ','.join((str(x) for x in rule_object_ids))
            try:
                self.set_imagined_state(timestep)
                self.enter_obj(enter_obj_input)
                self.update_view()
            except:
                print "enter_obj failed for objects {}".format(enter_obj_input)
                print "remember, a learned rule may involve objects that did not appear in the same timestep"
                self.window_timestep = 0
                self.imagined_timestep = 0

        self.rules_buttons = []
        # self.rules_labels = []
        curr_rule = Label(self.rules_frame, text="RULES:")
        curr_rule.grid(row=0, column=0, sticky=W)

        for i in range(len(self.th.learned_rules)):
            # curr_rule = Label(self.rules_frame, text=str(self.th.learned_rules[i]))
            curr_button = Button(self.rules_frame, text=str(self.th.learned_rules[i]), command=lambda j=i: view_rule(j))

            # curr_rule.grid(row=j, column=0)
            curr_button.grid(row=i+1, column=0, sticky=W)

            # self.rules_labels.append(curr_rule)
            self.rules_buttons.append(curr_button)

    def enter_class(self, class_ids=None):
        if class_ids == None:
            class_ids = self.class_entry.get()

        class_ids = map(lambda x: int(x), class_ids.split(','))
        new_timestep = self.get_timestep_with_classes(set(class_ids))

        if new_timestep is not None:
            # self.set_timestep(new_timestep)
            self.set_imagined_state(new_timestep)

            obj_ids = [id for id in self.trajectory[self.window_timestep] if self.trajectory[self.window_timestep][id]['class_name'] in class_ids]
            img = np.zeros([self.game_height,self.game_width])
            for obj_id in obj_ids:
                current_obj = self.trajectory[self.window_timestep][obj_id]
                if obj_id < 0:
                    print "Object {} is an EOS object and doesn't have a mask. Bounding box: {}".format(
                        obj_id, current_obj['bounding_box'])
                else:
                    x, y, w, h = current_obj['bounding_box']
                    img[y:y+h, x:x+w] = self.number_to_image[current_obj['shape_mask_num']]
            img /= 255.
            img = np.kron(img, np.ones((3,3)))
            self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
            self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
            self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)
        else:
            print "Didn't find classes {}".format(class_ids)

    def enter_obj(self, obj_ids=None):
        if obj_ids == None:
            obj_ids = self.obj_entry.get()
        obj_ids = map(lambda x: int(x), obj_ids.split(','))
        new_timestep = self.get_timestep_with_objects(set(obj_ids))
        if new_timestep is not None:
            # self.set_timestep(new_timestep)
            self.set_imagined_state(new_timestep)
            img = np.zeros([self.game_height,self.game_width])
            for obj_id in obj_ids:
                current_obj = self.trajectory[self.window_timestep][obj_id]
                x, y, w, h = current_obj['bounding_box']
                img[y:y+h, x:x+w] = self.number_to_image[current_obj['shape_mask_num']]
            img /= 255.
            img = np.kron(img, np.ones((3,3)))
            self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
            self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
            self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)
        else:
            print "Didn't find objects: {}".format(obj_ids)

    def get_object_sprites(self):
        last_id = self.obj_id

        self.obj_id = int(self.obj_entry.get())

        if last_id!=self.obj_id:
            self.obj_id_cntr = 0
        else:
            self.obj_id_cntr += 1

        num_views = len(self.all_views[self.obj_id])
        hsh = self.all_views[self.obj_id][self.obj_id_cntr % num_views]
        sprite, count = self.hashes_to_sprites[hsh]

        quote = "counts for below sprite: {}".format(count)
        self.object_info.set(quote)

        sprite = sprite[:,:,0]
        sprite = np.rot90(sprite)
        h,w = sprite.shape
        img = np.zeros([self.game_height, self.game_width])

        x,y=10,10
        img[x:x+h, y:y+w] = sprite
        img /= 255.
        img = np.kron(img, np.ones((3, 3)))
        self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
        self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
        self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)

    def enter_time(self):
        timestep =  int(self.time_entry.get())
        self.set_imagined_state(timestep)
        self.set_timestep(timestep)

    def update_state_positions(self):
        NEW_DILATION = 1
        x_offset = (NEW_DILATION*self.game_width)/2.
        y_offset = (NEW_DILATION*self.game_height)/2.

        for state, action in self.sah:
            ## when getting information from a SAH, we have to change screen dimensions
            # h, w = state['props']['size']
            # h, w = h*SIZE_DILATION, w*SIZE_DILATION
            # state['props']['size'] = (h, w)
            for _id, instance in state['instances'].items():
                pos = instance['position']
                instance['position'] = (NEW_DILATION*pos[0] - x_offset,
                                        NEW_DILATION*pos[1] - y_offset)

                if 'bounding_rect_dimensions' in instance:
                    w, h = instance['bounding_rect_dimensions']
                    ## debugging hack; remove soon
                    # if w*h > 1000:
                    #     state['instances'].pop(_id)

    def set_imagined_state(self, timestep):
        self.imagined_timestep = timestep
        state, action = self.sah[self.imagined_timestep]
        self.set_timestep(self.imagined_timestep)
        self.theory_scene.set_state(
            state,
            planner_state=False,
            create_mode=True,
            continuous_motion=False, # HACK(JP): set for non continuous games
        )
        self.update_imagined_state(state)

    def next_imagined_state(self):
        _, action = self.sah[self.imagined_timestep]
        print action
        self.theory_scene.step(action=action)
        state = self.theory_scene.get_state()
        self.imagined_timestep = self.imagined_timestep + 1
        self.set_timestep(self.imagined_timestep)
        self.update_imagined_state(state)

    def update_imagined_state(self, state):
        # Update display in GUI
        mod_display_state(state, self.theory_scene, save_images=True,
                      game_name=self.game_name, timestep=self.imagined_timestep)

        image_path = 'inference/imagined_states/{}/{}_{}.png'.format(
            self.game_name, self.game_name, self.imagined_timestep)
        img = Image.open(image_path).resize(
        (SIZE_DILATION*self.game_width, SIZE_DILATION*self.game_height))
        self.img1 = ImageTk.PhotoImage(img)
        self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)

    def translate_rules(self, rules):
        def translate(rule):
            from copy import deepcopy
            r = deepcopy(rule)
            print r.conditions
            for elem in r.conditions:
                for param in elem.params:
                    translation = CLASS_MAP[FLAGS.game_name][param.class_name]
                    param.class_name = translation
            print r.effect
            # for elem in r.effect:
            param = r.effect.params[0]
            translation = CLASS_MAP[FLAGS.game_name][param.class_name]
            param.class_name = translation

            return r

        output = []
        for elem in rules:
            output.append(translate(elem))
        return output
# root window created. Here, that would be the only window, but
# you can later have windows within windows.

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description="GUI for visualizing tracked trajectories and detected events.")
#     parser.add_argument("--game_name", type=str, default='SpaceInvaders', help="game name")
#     args = parser.parse_args()
#     game_name = args.game_name


# root = Tk()

# root.geometry("1400x800")

# #creation of an instance
# app_window = Window(root, game_name=game_name)

# #mainloop
# root.mainloop()

flags.DEFINE_string("game", None,
                     "Name of game executed.")

flags.DEFINE_integer(
    "num_timesteps",
    250,
    "Number of timesteps to take in recorded trajectory.",
)
flags.DEFINE_integer(
    "generic_burn", 0, "Number of timesteps of generic burn-in.", short_name="gb",
)
flags.DEFINE_integer(
    "class_burn",
    5,
    "Number of timesteps of burn-in for class information collection.",
    short_name="cb",
)

flags.DEFINE_boolean("make_movie", False,
                     "Indicate whether to make movie from plan.")
flags.DEFINE_string(
    "experiment_id", time.strftime("%Y%m%d_%H%M%S") + str(time.time())[-2:] , "ID for the current experiment."
)
flags.DEFINE_string(
    "date", time.strftime("%Y.%m.%d") , "Current date."
)

flags.DEFINE_list("resolution", ["640", "480"],
                  "Screen Resolution.", short_name="s")
flags.DEFINE_integer("framerate", 60, "Framerate (FPS).", short_name="t")

flags.DEFINE_integer(
    "record", None, "Record the first [] timesteps", short_name="m")
flags.DEFINE_boolean(
    "fullscreen", False, "Set display mode to full screen.", short_name="f"
)
flags.DEFINE_boolean("doublebuf", False,
                     "Allow double buffering.", short_name="d")
flags.DEFINE_boolean(
    "hwsurface", False, "Use hardware surface, only in fullscreen.", short_name="x"
)
flags.DEFINE_boolean("opengl", False, "Use OpenGL.", short_name="o")
flags.DEFINE_boolean("resizable", False,
                     "Make window resizable.", short_name="r")
flags.DEFINE_boolean(
    "noframe", False, "Display window will have no border.", short_name="n"
)

flags.DEFINE_boolean("headless", False, "Run the engine without a screen.")
flags.DEFINE_boolean("debug", False, "Enable debugger tools.")
flags.DEFINE_boolean("AppleMagnifiedMode", None,
                     "Boost perfomance on retina displays.")
flags.DEFINE_string("game_name", "SpaceInvaders", "Name of game executed.")
FLAGS = flags.FLAGS

def main(argv):
    # parser.add_argument("--game_name", type=str,
                        # default='SpaceInvaders', help="game name")
    # args = parser.parse_args()
    game_name = FLAGS.game_name
    FLAGS.game = game_name

    root = Tk()

    root.geometry("1440x800")

    #creation of an instance
    app_window = Window(root, game_name=game_name)

    #mainloop
    root.mainloop()

if __name__ == "__main__":
    app.run(main)
