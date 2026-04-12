import tkFileDialog
import cPickle as pickle
import pprint
from matplotlib import cm
import json
import numpy as np
import os
import argparse

# Simple enough, just import everything from tkinter.
from tkinter import *

#download and install pillow:
# http://www.lfd.uci.edu/~gohlke/pythonlibs/#pillow
from PIL import Image, ImageTk

from IPython import embed

# DEFAULT_FOLDER = 'tmp/'

window_exceptions = {
    # HACK(GENERAL: Hard coding - Screen size)
    'Carnival': (250, 160)
}

# Here, we are creating our class, Window, and inheriting from the Frame
# class. Frame is a class from the tkinter module. (see Lib/tkinter/__init__)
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

        nextTimestepButton = Button(self, text="->",command=lambda: self.set_timestep(self.window_timestep+1))

        previousTimestepButton = Button(self, text="<-",command=lambda: self.set_timestep(self.window_timestep-1))

        toggleViewButton = Button(
            self, text="Toggle object view", command=self.toggle_object_view)

        self.canv = Canvas(self, width=3*self.game_width, height=3*self.game_height, bg='green')
        self.old_image = self.canv.create_image(0, 0, anchor=NW)
        self.current_obj = None
        self.obj_id = None
        self.obj_id_cntr = 0

        self.object_view = StringVar()
        self.object_view.set('Current Object View: classes')
        self.object_view_label = Label(self, textvariable=self.object_view, wraplength=300)
        self.object_view_label.place(x=0, y=100)
        self.object_view_key = 0
        self.object_views = {0:'classes', 1:'persistent_objects', 2:'instances', 3: 'interpolated_trajectory'}

        # self.TextFrame = Frame(self, width =200, height = 700)
        # self.T = Text(self.TextFrame, height=200, width=700)
        # self.S = Scrollbar(self)
        # self.TextFrame.place(x=480, y=150)
        # self.S.config(command=self.T.yview)
        # self.T.config(yscrollcommand=self.S.set)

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

        self.wipe_slate_button = Button(self, text="WIPE SLATE", command=self.wipe_slate)
        self.wipe_slate_button.place(x=1000, y=90)

        self.obj_canv = Canvas(self, width=3*self.game_width, height=3*self.game_height, bg='blue')
        self.obj_old_image = self.obj_canv.create_image(0, 0, anchor=NW)
        self.obj_canv.place(x=950, y=150)

        # placing the button on my window
        # gameFolderButton.place(x=0, y=0)
        # imageFolderButton.place(x=210, y=0)
        # eventsFileButton.place(x=250, y=0)
        gameFolderButton.grid(row=0, column=0, sticky=W)
        imageFolderButton.grid(row=0, column=1, sticky=W)
        eventsFileButton.grid(row=0, column=2, sticky=W)
        previousTimestepButton.grid(row=1, column=1)
        nextTimestepButton.grid(row=1, column=2)
        toggleViewButton.grid(row=2, column=0, sticky=W)
        self.canv.place(x=0, y=150)
        # self.canv.grid(row=2)
        # self.obj_canv.place(x=500, y=150)
        self.load_default_folder()

        self.update_view()

    def client_exit(self):
        exit()


    def load_default_folder(self):
        if self.game_name != None:
            filename = 'conncomp/perception/tmp/{}'.format(game_name)
            try:
                self.image_folder = filename
            except:
                pass

            try:
                self.th = pickle.load( open( filename + '/th.p', "rb" ) )
                self.build_rules_buttons()
            except:
                pass

            try:
                self.trajectory, self.number_to_image = pickle.load( open( filename + '/trajectory.p', "rb" ) )
            except:
                pass

            try:
                self.hashes_to_sprites = pickle.load( open (filename + '/hashes_to_sprites.p', 'rb'))
            except:
                pass

            try:
                self.all_views = pickle.load(open(filename + '/all_views.p', 'rb'))
            except:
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
        img = np.zeros([self.game_width,self.game_height])
        img = np.kron(img, np.ones((3,3)))
        self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
        self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
        self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)


    def toggle_object_view(self):
        self.object_view_key += 1
        self.update_view_image()

    def update_view(self):
        self.update_view_image()
        self.update_view_text()

    def update_view_image(self):
        if self.image_folder == None:
            return
        self.object_view.set('Current Object View: ' + self.object_views[self.object_view_key % 4])
        image_path = self.image_folder + '/{}/{}_{}.png'.format(self.object_views[self.object_view_key % 4], self.game_name, self.window_timestep)
        # image_path = '/Users/BhavikNagda/Desktop/UROP Work/VGTranspiler/perception/tmp/SpaceInvaders_{}.png'.format(15)
        # logging.info(image_path)
        self.image = Image.open(image_path).resize((3*self.game_width, 3*self.game_height))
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
        for timestep in range(len(self.trajectory)):
            shifted_timestep = (timestep + self.window_timestep) % len(self.trajectory)
            if ids.issubset(set(map(lambda obj: obj['class_name'], self.trajectory[shifted_timestep].values()))):
                return shifted_timestep

    def get_timestep_with_objects(self, ids):
            for timestep in range(len(self.trajectory)):
                shifted_timestep = (timestep + self.window_timestep) % len(self.trajectory)
                if ids.issubset(set(self.trajectory[shifted_timestep].keys())):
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
            # logging.info(i)
            rule = self.th.learned_rules[i]
            rule_object_ids, _ = rule.get_associated_objects()
            # timestep = self.get_timestep_with_objects(rule_object_ids)
            timestep = self.get_next_timestep_from_rule(rule)

            self.window_timestep = timestep
            self.enter_obj(','.join((str(x) for x in rule_object_ids)))
            self.update_view()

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
        self.set_timestep(new_timestep)

        obj_ids = [id for id in self.trajectory[self.window_timestep] if self.trajectory[self.window_timestep][id]['class_name'] in class_ids]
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

    def enter_obj(self, obj_ids=None):
        if obj_ids == None:
            obj_ids = self.obj_entry.get()
        obj_ids = map(lambda x: int(x), obj_ids.split(','))
        new_timestep = self.get_timestep_with_objects(set(obj_ids))
        self.set_timestep(new_timestep)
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
        time = int(self.time_entry.get())
        self.set_timestep(time)

        # current_obj = self.trajectory[self.window_timestep][obj_id]
        # img = np.zeros([210, 160])
        # x, y, w, h = current_obj['bounding_box']
        # img[y:y+h, x:x+w] = self.number_to_image[current_obj['shape_mask_num']]
        # img /= 255.
        # img = np.kron(img, np.ones((3, 3)))
        # self.im1 = Image.fromarray(np.uint8(cm.gist_earth(img)*255))
        # self.img1 = ImageTk.PhotoImage(self.im1)  # PIL solution
        # self.obj_canv.itemconfig(self.obj_old_image, image=self.img1)


# root window created. Here, that would be the only window, but
# you can later have windows within windows.

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="GUI for visualizing tracked trajectories and detected events.")
    parser.add_argument("--game_name", type=str, default='SpaceInvaders', help="game name")
    args = parser.parse_args()
    game_name = args.game_name


root = Tk()

root.geometry("1400x800")

#creation of an instance
app = Window(root, game_name=game_name)

#mainloop
root.mainloop()
