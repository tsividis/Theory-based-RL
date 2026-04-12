"""
make_movie.py
----------
Make movie (.avi) from a sequence of game states.

Thi purpose of this script is to provide a function that allows anyone to create a movie
using the state action history of a game or the state action history that outputs a
planner when creating a plan.

----------
Considerations:
    - Beware of running two or more simultaneous games in single computer with
        make_movie turned "on". This script finds the latest modified directory and
        saves its output there. This logic enters in conflict with simultaneous
        executions.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import defaultdict
import colorsys
import copy
from copy import deepcopy
from datetime import datetime
import glob
import os

# Third party
from absl import app
from absl import flags
FLAGS = flags.FLAGS
from absl import logging
import cv2
from IPython import embed

# local files
from vgtranspiler.engine.game import BasicGame, graphics
from inference.theory import Theory
from perception.conncomp.utils import rgb2hsv, hsv2rgb
from vgtranspiler.engine.scene import BasicScene

# Environment
FLAGS = flags.FLAGS
insaturation_map = defaultdict(lambda: None)

####################
#                  #
#      Public      #
#                  #
####################

def generate_game_movie(timestep, movie_creation_frequency):
    """Generate movie from game states.
    """
    if timestep % movie_creation_frequency == 0 and timestep > 1 and FLAGS.make_movie:
        logging.info("Creating Movie...")
        since_frame = timestep - movie_creation_frequency + 1
        logging.info('inside inside. out {}, since {}'.format(FLAGS.experiment_outpath, since_frame))
        make_raw_movie_in_chunks(FLAGS.experiment_outpath, since_frame)
        # Delete images in img folser
        clear_imgs_directory(FLAGS.experiment_outpath)

def clear_imgs_directory(experiment_path):
    """Clear all images in  ./imgs directory.
    """
    img_directory = "imgs"
    image_root = os.path.join(experiment_path, img_directory)
    for file in glob.glob(image_root + "/*.png"):
        os.remove(file)


def make_movie_in_chunks(experiment_path, since_step):
    img_directory = "imgs"
    image_root = os.path.join(experiment_path, img_directory)
    temp_movie_path = os.path.join(experiment_path, "temp_movie.avi".format(img_directory, experiment_path.split('/')[-2]))
    old_movie_path = os.path.join(experiment_path, "old_movie.avi".format(img_directory, experiment_path.split('/')[-2]))
    new_movie_path = os.path.join(experiment_path, "{}_movie_{}.avi".format(img_directory, experiment_path.split('/')[-2]))
    game = experiment_path.split('/')[-4]

    if os.path.exists(new_movie_path):

        os.rename(new_movie_path, old_movie_path)
        create_movie = "ffmpeg -y -start_number {} -i {}/{}_%d.png -vcodec mpeg4 {}".format(since_step, image_root, game, temp_movie_path)
        append_with_history = 'ffmpeg -y -i "concat:{}|{}" -c copy {}'.format(old_movie_path, temp_movie_path, new_movie_path)

        os.system(create_movie)
        os.system(append_with_history)
        os.remove(temp_movie_path)
        os.remove(old_movie_path)
    else:
        create_movie = "ffmpeg -y -start_number {} -i {}/{}_%d.png -vcodec mpeg4 {}".format(since_step, image_root, game, new_movie_path)
        os.system(create_movie)

def make_raw_movie_in_chunks(experiment_path, since_step):
    img_directory = "raw_frames"
    image_root = os.path.join(experiment_path, img_directory)
    temp_movie_path = os.path.join(experiment_path, "temp_movie.avi".format(img_directory, experiment_path.split('/')[-2]))
    old_movie_path = os.path.join(experiment_path, "old_movie.avi".format(img_directory, experiment_path.split('/')[-2]))
    new_movie_path = os.path.join(experiment_path, "movie_{}.avi".format(experiment_path.split('/')[-2]))
    game = experiment_path.split('/')[-4]
    capsule_path = "~/capsule/results/movie_{}.avi".format(experiment_path.split('/')[-2])


    if os.path.exists(new_movie_path):

        os.rename(new_movie_path, old_movie_path)
        create_movie = "ffmpeg -y -start_number {} -i {}/timestep_%d.png -vcodec mpeg4 {}".format(since_step, image_root, temp_movie_path)
        append_with_history = 'ffmpeg -y -i "concat:{}|{}" -c copy {}'.format(old_movie_path, temp_movie_path, new_movie_path)
        copy_to_results = 'cp {} {}'.format(new_movie_path, capsule_path)

        os.system(create_movie)
        os.system(append_with_history)
        os.system(copy_to_results)
        os.remove(temp_movie_path)
        os.remove(old_movie_path)
    else:
        create_movie = "ffmpeg -y -start_number {} -i {}/timestep_%d.png -vcodec mpeg4 {}".format(since_step, image_root, new_movie_path)
        os.system(create_movie)
        copy_to_results = 'cp {} {}'.format(new_movie_path, capsule_path)
        os.system(copy_to_results)

def make_movie_from_plan(plan, scene):
    """Orchestrating function for movie creation from plan.

    Create a movie in folder XXX with filename XXX.avi that is composed from
    state-action history contained in plans.

    Args:
        plans (list): currently plan is a tuple that contains many values, the first one
            is currently the plan.
        scene (obj): scene object for state management.
    """
    # get states and insaturate
    states = []
    for elem in plan:
        state = elem["state"]
        for id, instance in state["instances"].iteritems():
            insaturated_color = instance["color"]
            # insaturated_color = _insaturate(instance["color"])  # NOTE(JP): Bug invalid color code.
            instance["color"] = insaturated_color
        states.append(state)

    # generate movie
    _generate_images(states, scene)
    record_path = "/"
    record_path = record_path.join(scene.record_path.split("/")[:-1])

    _images_to_video(parent_dir=record_path)


def make_movie_from_frames(frames, scene, timestep):
    """Orchestrating function for movie creation from frames.

    Create a movie in folder XXX with filename XXX.avi that is composed from
    states contained in frames.

    Args:
        frames (list): list of game states.
        scene (obj): scene object for state management.
    """

    # get states and insaturate
    states = []
    for state in frames:
        # for id, instance in state["instances"].iteritems():
        #     insaturated_color = _insaturate(instance["color"])
        #     instance["color"] = insaturated_color
        states.append(state)

    # generate movie
    _generate_images(states, scene, timestep)
    record_path = "/"
    record_path = record_path.join(scene.record_path.split("/")[:-1])
    _images_to_video(parent_dir=record_path)

# FIXME(JP): add hold_limit.
def rebuild_plan_frame_by_frame(plan, scene, action_limit, hold_limit, timestep):
    """Make a movie frame by frame of a state action history.
        Args:
            plan (list): list of steps of plan.
            scene (obj): game simulator.
            ACTION_LIMIT (int): Max number of actions that an agent can take.
            discrete_game (bool): True for discrete games. False otherwise.
        """
    imagined_states = []
    for elem in plan:
        _imagined_state = scene.frame_simulate(
            state=elem["parent_state"],
            action=elem["action"],
            action_limit=action_limit,
            hold_action=elem["state"]["hold_action"],
            hold_limit=hold_limit,
            record=FLAGS.make_movie,
            name=[FLAGS.game_name],
        )
        imagined_states += _imagined_state
    movie_states = deepcopy(imagined_states)
    return movie_states


def display_state(state, scene, game=None, save_images=False, game_name=None, timestep=None):
    """Display single state in screen.

    Args:
        states (dict): game description.
        scene: (obj) game simulator.
    """
    # Apparently I have to create a new game in order for the scenes to have some window to display in.
    # if game is None:
    game = BasicGame()
    kwargs = {}
    _state = copy.deepcopy(state)
    for _, obj in _state["instances"].iteritems():
        obj["velocity"] = (0.,0.)


    # Get things from flags
    display_options = (
        (graphics.Graphics2D.FULLSCREEN if FLAGS.fullscreen else 0)
        | (graphics.Graphics2D.DOUBLEBUF if FLAGS.doublebuf else 0)
        | (graphics.Graphics2D.HWSURFACE if FLAGS.hwsurface else 0)
        | (graphics.Graphics2D.OPENGL if FLAGS.opengl else 0)
        | (graphics.Graphics2D.RESIZABLE if FLAGS.resizable else 0)
        | (graphics.Graphics2D.NOFRAME if FLAGS.noframe else 0)
    )
    fps = FLAGS.framerate
    headless = FLAGS.headless
    record = FLAGS.record
    flags = display_options
    resolution = FLAGS.resolution
    resolution = (int(FLAGS.resolution[0]), int(FLAGS.resolution[1]))
    if state['props']['size']:
        w, h = state['props']['size']
        resolution = (w,h)

    display = graphics.Graphics2D.create_display(
        resolution=resolution, flags=flags, depth=0
    )
    kwargs["display"] = display
    kwargs["fps"] = fps
    kwargs["name"] = [FLAGS.game_name]
    kwargs["record"] = True
    kwargs["date"] = FLAGS.date
    kwargs["experiment_id"] = FLAGS.experiment_id
    kwargs["game_name"] = FLAGS.game_name
    kwargs["timestep"] = timestep

    # # insaturate state
    # for id, instance in _state["instances"].iteritems():
    #     insaturated_color = _insaturate(instance["color"])
    #     instance["color"] = insaturated_color

    # Manage display of state
    scene.init_replay(same_folder=False, **kwargs)
    scene.init(**kwargs)
    # rebuild scene
    scene.set_state(_state, create_mode=True, planner_state=False)
    # add created scenes to game to display
    game.add(scene)

    # manage display
    game.scene.update(**kwargs)
    game.scene.display(**kwargs)
    game.scene.update(**kwargs)

    if save_images:
        imagined_states_path = "inference/imagined_states/{}/".format(game_name)
        if not os.path.exists(imagined_states_path):
            os.makedirs(imagined_states_path)
        game.scene.graphics.save_display(imagined_states_path+"{}_{}.png".format(game_name, timestep))

    # HACK: save display as an image
    # game.scene.graphics.save_display(game.scene.record_path + "/image_" + datetime.now().strftime('%M.%S.%f') + '.png')

    return game

def mod_display_state(state, scene, save_images=False, game_name=None, timestep=None):
    """Display single state in screen.

    Args:
        states (dict): game description.
        scene: (obj) game simulator.
    """
    # Apparently I have to create a new game in order for the scenes to have some window to display in.
    # if game is None:
    kwargs = {}
    _state = copy.deepcopy(state)
    _scene = BasicScene(scene.lexicon)
    for _, obj in _state["instances"].iteritems():
        obj["velocity"] = (0.,0.)

    # Get things from flags
    display_options = (
        (graphics.Graphics2D.FULLSCREEN if FLAGS.fullscreen else 0)
        | (graphics.Graphics2D.DOUBLEBUF if FLAGS.doublebuf else 0)
        | (graphics.Graphics2D.HWSURFACE if FLAGS.hwsurface else 0)
        | (graphics.Graphics2D.OPENGL if FLAGS.opengl else 0)
        | (graphics.Graphics2D.RESIZABLE if FLAGS.resizable else 0)
        | (graphics.Graphics2D.NOFRAME if FLAGS.noframe else 0)
    )
    fps = FLAGS.framerate
    headless = FLAGS.headless
    record = FLAGS.record
    flags = display_options
    resolution = FLAGS.resolution
    resolution = (int(FLAGS.resolution[0]), int(FLAGS.resolution[1]))
    if state['props']['size']:
        w, h = state['props']['size']
        resolution = (w,h)

    display = graphics.Graphics2D.create_display(
        resolution=resolution, flags=flags, depth=0
    )
    kwargs["display"] = display
    kwargs["fps"] = fps
    kwargs["name"] = [FLAGS.game_name]
    kwargs["record"] = True
    kwargs["date"] = FLAGS.date
    kwargs["experiment_id"] = FLAGS.experiment_id
    kwargs["game_name"] = FLAGS.game_name
    kwargs["timestep"] = timestep

    # Manage display of state
    _scene.init_replay(same_folder=False, **kwargs)
    _scene.init(**kwargs)
    # rebuild scene
    _scene.set_state(_state, create_mode=True, planner_state=False)

    # manage display
    if 'display' in kwargs and kwargs['display']:
        _scene.graphics.update(**kwargs)
    # manage display
    _scene.display(**kwargs)

    if save_images:
        imagined_states_path = "inference/imagined_states/{}/".format(game_name)
        if not os.path.exists(imagined_states_path):
            os.makedirs(imagined_states_path)
        _scene.graphics.save_display(imagined_states_path+"{}_{}.png".format(game_name, timestep))

####################
#                  #
#      Private     #
#                  #
####################

def _generate_images(states, scene, timestep):
    """Take snapshots of display for every recreated scene from state action history.

    Args:
        states (dict): list of states in proper format.
        scene (obj): game simulator.
    """
    # HACK: Don't record movie when you are in headless mode on.
    headless = FLAGS.headless
    if headless:
        return

    # Apparently I have to create a new game in order for the scenes to have some
    # window to display in.
    game = BasicGame()
    kwargs = {}

    # Get things from flags
    display_options = (
        (graphics.Graphics2D.FULLSCREEN if FLAGS.fullscreen else 0)
        | (graphics.Graphics2D.DOUBLEBUF if FLAGS.doublebuf else 0)
        | (graphics.Graphics2D.HWSURFACE if FLAGS.hwsurface else 0)
        | (graphics.Graphics2D.OPENGL if FLAGS.opengl else 0)
        | (graphics.Graphics2D.RESIZABLE if FLAGS.resizable else 0)
        | (graphics.Graphics2D.NOFRAME if FLAGS.noframe else 0)
    )
    fps = FLAGS.framerate
    headless = FLAGS.headless
    record = FLAGS.record
    flags = display_options
    resolution = FLAGS.resolution
    resolution = (int(FLAGS.resolution[0]), int(FLAGS.resolution[1]))
    w = FLAGS.game_width
    h = FLAGS.game_height
    if states[0]['props']['size']:
        w, h = states[0]['props']['size']
        resolution = (w,h)

    update_state_positions(states, w, h)

    display = graphics.Graphics2D.create_display(
        resolution=resolution, flags=flags, depth=0
    )
    kwargs["display"] = display
    kwargs["fps"] = fps
    kwargs["name"] = [FLAGS.game_name]
    kwargs["record"] = True
    kwargs["date"] = FLAGS.date
    kwargs["experiment_id"] = FLAGS.experiment_id
    kwargs["game_name"] = FLAGS.game_name
    kwargs["timestep"] = timestep

    for index, state in enumerate(states):
        # init recording config
        if index == 0:
            scene.init_replay(same_folder=False, **kwargs)
            scene.init(**kwargs)
        # rebuild scene
        scene.set_state(state, create_mode=True)
        # add created scenes to game to display
        game.add(scene)
        # manage display
        game.scene.update(**kwargs)
        game.scene.display(**kwargs)
        game.scene.update(**kwargs)

        # save display
        game.scene.graphics.save_display(
            game.scene.record_path
            + "/image_"
            + datetime.now().strftime("%M.%S.%f")
            + ".png"
        )


def _all_subdirs_of(directory="."):
    """Return all subdirectories for a specific directory.

    Args:
        directory (string): parent directory.
    """
    result = []
    for d in os.listdir(directory):
        directory_d = os.path.join(directory, d)
        if os.path.isdir(directory_d) and "checkpoints" not in directory_d:
            result.append(directory_d)
    return result


def _images_to_video(fps=1, parent_dir='experiments'):
    """Create (.avi) movie file from images in latest modified directory with images.

    Args:
        fps (int, optional): Frames per second configuration for video. Defaults to 1.
    """
    # get images file names from last modified directory
    img_array = []
    latest_subdir = max(
        _all_subdirs_of(parent_dir), key=os.path.getmtime
    )
    images_dir = latest_subdir + "/*.png"
    images = list(glob.glob(images_dir))
    images.sort()

    # read images from directory
    try:
        for filename in images:
            img = cv2.imread(filename)
            height, width, layers = img.shape
            size = (width, height)
            img_array.append(img)
    except:
        raise "Possibly two games running in parallel. Path for retrieving images is messed up."

    # create movie
    mov_name = latest_subdir + "/movie_" + datetime.now().strftime("%M.%S.%f") + ".avi"
    out = cv2.VideoWriter(mov_name, cv2.VideoWriter_fourcc(*"DIVX"), fps, size)
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()


def _insaturate(saturated_rgb):
    """Insaturate RGB representation.

    Args:
        saturated_rgb (tuple): a saturatedtuple that contains (r,g,b) representation.

    Returns:
        tuple: a tuple that contains insaturated (r,g,b) representation.
    """
    # check cache
    if insaturation_map[saturated_rgb]:
        return insaturation_map[saturated_rgb][0]

    # insaturate color
    r, g, b = saturated_rgb

    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    _s = min(s, 0.25) # TODO: compute differently

    # save in cache
    insaturation_map[saturated_rgb] = (colorsys.hsv_to_rgb(h,_s,v), s)

    return colorsys.hsv_to_rgb(h, _s, v)

def update_state_positions(states, game_width, game_height):
    NEW_DILATION = 1
    x_offset = (NEW_DILATION*game_width)/2.
    y_offset = (NEW_DILATION*game_height)/2.

    for state in states:
        for _id, instance in state['instances'].items():
            pos = instance['position']
            instance['position'] = (NEW_DILATION*pos[0] - x_offset,
                                    NEW_DILATION*pos[1] - y_offset)

            if 'bounding_rect_dimensions' in instance:
                w, h = instance['bounding_rect_dimensions']

def create_movie_from_files():
    outpath = "./experiments/{}/{}/{}/{}".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)

    if os.path.exists(outpath):
        perception_imgs_to_video(fps=30, parent_dir=outpath)

def perception_imgs_to_video(fps=1, parent_dir='experiments'):
    """Create (.avi) movie file from the img folder within every experiment folder.

    Args:
        fps (int, optional): Frames per second configuration for video. Defaults to 1.
    """
    # get images file names from last modified directory
    img_dir = parent_dir + "/imgs"
    img_array = []
    images_dir = img_dir + "/*.png"
    images = glob.glob(images_dir)
    images.sort(key=os.path.getmtime)

    # read images from directory
    # try:
    for filename in images:
        img = cv2.imread(filename)
        height, width, layers = img.shape
        size = (width, height)
        img_array.append(img)
    # except:
    #     raise "Possibly two games running in parallel. Path for retrieving images is messed up."

    # create movie
    mov_name = parent_dir + "/movie_{}.avi".format(FLAGS.experiment_id)
    out = cv2.VideoWriter(mov_name, cv2.VideoWriter_fourcc(*"DIVX"), fps, size)
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()

def resize_image(src, scale_percent=25):
    width = int(src.shape[1] * scale_percent / 100)
    height = int(src.shape[0] * scale_percent / 100)
    dsize = (width, height)
    output = cv2.resize(src, dsize, interpolation=cv2.INTER_AREA)
    return output