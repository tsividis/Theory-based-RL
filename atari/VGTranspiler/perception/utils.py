"""
utils.py
----------
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import os

# Third party
import ipdb
from IPython import embed
import imageio
import numpy as np
# import pygame

# LOCAL
from vgengine.systems import control

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def listdir(path):
    for f in os.listdir(path):
        if not f.startswith("."):
            yield f


def bgr_to_hsv(b, g, r):
    return rgb_to_hsv(r, g, b)


def rgb_to_hsv(r, g, b):

    # R, G, B values are divided by 255
    # to change the range from 0..255 to 0..1:
    r, g, b = r / 255.0, g / 255.0, b / 255.0

    # h, s, v = hue, saturation, value
    cmax = max(r, g, b)  # maximum of r, g, b
    cmin = min(r, g, b)  # minimum of r, g, b
    diff = cmax - cmin  # diff of cmax and cmin.

    # if cmax and cmax are equal then h = 0
    if cmax == cmin:
        h = 0

    # if cmax equal r then compute h
    elif cmax == r:
        h = (60 * ((g - b) / diff) + 360) % 360

    # if cmax equal g then compute h
    elif cmax == g:
        h = (60 * ((b - r) / diff) + 120) % 360

    # if cmax equal b then compute h
    elif cmax == b:
        h = (60 * ((r - g) / diff) + 240) % 360

    # if cmax equal zero
    if cmax == 0:
        s = 0
    else:
        s = (diff / cmax) * 100

    # compute v
    v = cmax * 100
    return h, s, v


def display_arr(screen, arr, video_size, transpose):
    arr_min, arr_max = arr.min(), arr.max()
    arr = 255.0 * (arr - arr_min) / (arr_max - arr_min)
    pyg_img = pygame.surfarray.make_surface(arr.swapaxes(0, 1) if transpose else arr)
    pyg_img = pygame.transform.scale(pyg_img, video_size)
    screen.blit(pyg_img, (0, 0))

def custom_policy(env, key_sequence):
    """returns gym actions corresponding to vgdl action sequence

    Args:
        env (gym.Env): gym environment
        key_sequence (list(int)): custom key sequence as vgdl keycodes

    Yields:
        int: gym action id for vgdl key
    """
    assert len(key_sequence) > 0

    vgdl_to_gym = {
        None: 'NOOP',
        control.Keyboard.K_UP: 'UP',
        control.Keyboard.K_DOWN: 'DOWN',
        control.Keyboard.K_LEFT: 'LEFT',
        control.Keyboard.K_RIGHT: 'RIGHT',
        control.Keyboard.K_SPACE: 'FIRE',
    }

    meanings = env.get_action_meanings()
    gym_actions = []

    for key in key_sequence:
        try:
            key = int(key)
        except TypeError:
            key = None
        meaning = vgdl_to_gym[key]
        assert meaning in meanings, 'action not valid for this game'
        action = meanings.index(meaning)
        logging.info('ACTION:', action)
        gym_actions.append(action)

    return gym_actions

def collect_video(
    env, num_timesteps=30, policy=None, seed=0, start_actions=None, reset_when_done=True
):
    """Use random policy in environment. Collect images and actions of game.

    Parameters
    ----------
    env : gym.Env
    num_timesteps: int
    policy : fn or None or list

    Returns
    -------
    imgs : [ np.ndarray ]
    actions : [ int ]
    """
    images = []
    actions = []
    lives = []
    rewards = []

    np.random.seed(seed)
    env.seed(seed)

    # select meaningful keys in game. Actions that consist of a single keypress.
    useful_actions = get_useful_actions(env)
    print "ACTIONS: ", [env.get_action_meanings()[action] for action in useful_actions]

    if (policy is None) or (policy == []):
        # Random Policy of basic useful action (LRUDS)
        policy = lambda s: np.random.choice(useful_actions)
    elif type(policy) is list:
        # custom VGDL action sequence to use as policy
        if len(policy) < num_timesteps:
            # automatically assume None actions after last real action
            policy = policy + [None]*(num_timesteps - len(policy))
        policy = custom_policy(env, policy)

    obs = env.reset()
    lives_dict = {}
    reward = 0

    # embed()
    # rendered = env.render(mode='rgb_array')
    # # XXX:Create directory for saving images:
    # video_size = [rendered.shape[1], rendered.shape[0]]
    # if zoom is not None:
    #     video_size = int(video_size[0] * zoom), int(video_size[1] * zoom)

    # logging.info(video_size)
    # logging.info(pygame.display.list_modes())
    # record = True # XXX: Modify here
    # dir_name = "{}_{}x{}".format(env.spec.id, video_size[0],video_size[1])
    # if not os.path.exists(dir_name):
    #     os.mkdir(dir_name)

    # screen = pygame.display.set_mode(video_size)

    if start_actions:
        for a in start_actions:
            obs, _, _, _ = env.step(a)

    i = 0
    for t in range(num_timesteps):

        # XXX: Record an image for each frame.
        # if obs is not None:
        #     rendered = env.render(mode='rgb_array')
        #     display_arr(screen, rendered, transpose=transpose,
        #                 video_size=video_size)
        # if record:
        # pygame.image.save(screen, dir_name+"/frame{}.jpeg".format(i))
        # i += 1

        images.append(obs)

        if type(policy) is list:
            action = policy[t]
        else:
            action = policy(obs)

        actions.append(translate_action(action, env))
        lives.append(lives_dict)
        rewards.append(reward)

        obs, reward, done, lives_dict = env.step(action)

        if done:
            if reset_when_done:
                obs = env.reset()
            else:
                break

    return images, actions, lives, rewards


def write_video(images, outfile, **kwargs):
    if len(images[0].shape) == 2:
        images = map(colorize_2d_arr, images)

    imageio.mimsave(outfile, images, **kwargs)
    logging.info("Wrote out video to {}".format(outfile))


def scale_image(img, scale):
    """
    Parameters
    ----------
    img : np.ndarray
    scale : int

    Returns
    -------
    scaled_img : np.ndarray
    """
    if len(img.shape) == 2:
        return img.repeat(scale, axis=0).repeat(scale, axis=1)
    assert len(img.shape) == 3 and img.shape[2] == 3
    return img.repeat(scale, axis=0).repeat(scale, axis=1)


## could consider:
# while count_in_scene > MAX_INSTANCES_IN_SCENE:
#     new_overlap_allowed = some_threshold
#     remove_objects_that_overlap(locs, threshold)

## you don't have to solve the sparsification problem right now. the point is, it can probably be solved.
# def remove_overlaps(loc, template, threshold):
#     new_locs = []
#     w, h = template.shape[::-1]

#     #loc[1], loc[0]: x, y
#     for pair in zip(*loc)

## don't make different rectangles for each location. make them for each mask and then compare rects you instantiate for them.
class Rect:
    def __init__(self, top_left_tuple, w, h):
        self.top_left = top_left_tuple
        self.w = w
        self.h = h

    @property
    def bottom_right(self):
        return (self.top_left[0] + self.w, self.top_left[1] + self.h)

    def __repr__(self):
        return "<Rect ({}x{}) at {})>".format(self.w, self.h, self.top_left)


## add threshold. draw this so it's easy to think about.
def do_objects_overlap(o1, o2, threshold=0):
    ## if one rectangle is to the left of the other
    if o1.top_left[0] > o2.bottom_right[0] or o1.bottom_right[0] < o2.top_left[0]:
        return False
    # If one rectangle is above other
    if o1.top_left[1] > o2.bottom_right[1] or o1.bottom_right[1] < o2.top_left[1]:
        return False

    return True
