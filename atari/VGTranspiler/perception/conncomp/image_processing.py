"""
image_processing.py
----------
Image processing functions.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import os
from random import randint

# Third party
from absl import logging
from absl import flags
FLAGS = flags.FLAGS
import cv2
import imageio
import ipdb
from IPython import embed
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm
from math import ceil

# Local
from perception.conncomp.utils import mask_img, open_gif, infer_background
from perception.conncomp.draw import (
    draw_object_labels,
    draw_text_banner,
    draw_controller_error_bars,
    draw_controller_labels,
    draw_logs
)

# New
from copy import deepcopy

# game_names = [
#     "Alien",
#     "Breakout",
#     "Carnival",
#     "DemonAttack",
#     "Freeway",
#     "MsPacman",
#     "Pong",
#     "SpaceInvaders",
# ]

game_names = ["SpaceInvaders"]
cwd = os.getcwd()
gif_filename = cwd + "/perception/gifs/{}/0/0.data.gif"
# gif_filename = "/home/loula/research/VGTranspiler/perception/gifs/{}/0/0.data.gif"


def parse_img(img, single_channel=False):
    """Transform image into 2D label map.

    Identify objects in image using connected components strategy with a 8-way
    connectivity. Output image has shape (img_height, img_width) with a single channel
    contains the label that corresponds to the identified object.

    Args:
        img (ndarray): 3D array that contains an image.

    Returns:
        ndarray: 2D array that pixel-wise object labels.
    """
    if not single_channel:
        # convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # apply threshold, color objects (black) and background (white)
    # HACK(GENERAL: Hard coding - Should variate with screen size?)
    ret, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # get pixel-wise object labels
    ret, labels = cv2.connectedComponents(255 - thresh)  # default: 8-way connectivity
    return labels


def color_parse(img):
    """Transform image into 2D label map taking color into account.

    Args:
        img (ndarray): 3D array that contains an image.

    Returns:
        ndarray: 2D array that pixel-wise object labels.
    ------
    TODO: Add comments.
    """
    # transform image to 2D array of RGB triplets
    all_rgb_codes = img.reshape(-1, img.shape[-1])

    # get unique RGB triplets
    unique_rgbs, counts = np.unique(all_rgb_codes, return_counts=True, axis=0)
    # get background: most common color for each frame
    background = tuple(unique_rgbs[np.argmax(counts)])
    # HACK(JP): Moog hard coded.
    if FLAGS.env == "moog":
        background = tuple((0,0,0))

    total_labels = 0
    master_labels = None

    # NOTE:
    # iterate over colors in image and label each color mask ato identify objects. Return
    # a single image with labels.
    for index, color in enumerate(unique_rgbs):

        # get color mask
        color_mask = cv2.inRange(img, color, color)

        # initi global label container
        if index == 0:
            master_labels = np.zeros_like(color_mask, dtype=np.int32)

        # TODO: We don't want to really do this
        # What we want is to create an object with the background mask.
        if tuple(color) == background:
            continue

        # TODO: substitute with single channel parsing function
        # ~~~~~~~~~~~~~~~~~~~~
        # invert mask
        color_mask = 255 - color_mask
        # apply threshold, color objects (black) and background (white)
        ret, mask = cv2.threshold(color_mask, 120, 255, cv2.THRESH_BINARY)

        inverted_mask = 255 - mask
        kernel = np.ones((2,2),np.uint8)
        # NOTE(JP): This is causing the image to displace 1 pixel.
        # Initally we needed it for Demon attack.
        # dilation = cv2.dilate(inverted_mask, kernel, iterations = 1)
        # inverted_mask = cv2.erode(dilation, kernel, iterations = 1)

        ret, labels = cv2.connectedComponents(inverted_mask)
        # ~~~~~~~~~~~~~~~~~~~~

        # get max label
        num_labels = np.max(labels)
        # offset label numbering by current global label count
        labels += total_labels * (labels > 0)
        # update global label count
        total_labels += num_labels
        # add labels to global label containter
        master_labels += labels

    return master_labels, background


def create_hue_dictionary():
    """Create map from label number to hue color value.

    Returns:
        ndarray: 1D array that maps labels to hue color value.
    """
    # create more hues than the current # of objects
    max_n_objects = 3000.0
    label_to_hue = 179.0 * np.arange(0, max_n_objects + 1) / max_n_objects + 20.0
    np.random.shuffle(label_to_hue)
    return label_to_hue


def color_image(
    trajectory_timestep,
    label_to_hue,
    save_name,
    object_to_class=None,
    objects_to_omit=[],
    add_labels=True,
    resize_factor=10,
    class_labels=False,
):
    """DEPRECATED
    Recreate image with colored object identification.

    Args:
        trajectory_timestep (dict): object labels associated to object informative dictionary.
        label_to_hue (ndarray): map from object label to hue color value.
        save_name (str): image output filename.

    Returns:
        ndarray: 3D array that contains an image.
    """

    try:
        w, h = trajectory_timestep["width"], trajectory_timestep["height"]
        colored_segmented_img = np.uint8(np.zeros_like(np.zeros((h, w))))
        # colored_segmented_img = np.uint8(
        # np.zeros_like(trajectory_timestep[0]["segmented_image"])
    # )
    except:
        print "in color_image bug"
        embed()

    try:
        if object_to_class != None:
            for obj_id in trajectory_timestep["objects"]:
                if obj_id not in objects_to_omit and obj_id != 0:
                    colored_segmented_img += np.uint8(
                        label_to_hue[int(trajectory_timestep["objects"][obj_id]["class_id"])] #object_to_class[obj_id]
                        * trajectory_timestep["objects"][obj_id]["segmented_image"]
                        / 255
                    )
                    # print "in image_processing"
                    # if obj_id==6:
                    #     print obj_id, label_to_hue[object_to_class[obj_id]], np.max(
                    #         label_to_hue[object_to_class[obj_id]] * trajectory_timestep['objects'][obj_id]["segmented_image"] / 255)

                    #     one_ch = np.uint8(label_to_hue[object_to_class[obj_id]] * trajectory_timestep['objects'][obj_id]["segmented_image"] / 255)
                    #     blank_ch = 255 * np.ones_like(colored_segmented_img)

                    #     to_convert = cv2.merge([one_ch, blank_ch, blank_ch])

                    #     img = cv2.cvtColor(
                    #         to_convert, cv2.COLOR_HSV2BGR)
                    #     embed()

        else:
            for obj_id in trajectory_timestep["objects"]:
                if obj_id != 0:
                    colored_segmented_img += np.uint8(
                        label_to_hue[obj_id]
                        * trajectory_timestep["objects"][obj_id]["segmented_image"]
                        / 255
                    )
    except:
        print "trajectory_timestep bug"
        embed()

    blank_ch = 255 * np.ones_like(colored_segmented_img)
    labeled_img = cv2.merge([colored_segmented_img, blank_ch, blank_ch])

    # set bg to black
    labeled_img[np.where(labeled_img[:, :, 0] == 0)] = 0

    # cvt to BGR for display
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)

    # set bg label to black
    # labeled_img[np.where((trajectory_timestep[0]["segmented_image"] != 0) and )] = 0

    # delete omitted objects
    for obj_id in objects_to_omit:
        if obj_id in trajectory_timestep["objects"]:
            labeled_img[
                np.where(trajectory_timestep["objects"][obj_id]["segmented_image"] != 0)
            ] = 0

    # NOTE:
    # This section slows everything down. Set add_labels to False and
    # resize_factor to 1, to speed up.

    # resize images
    resized_img = cv2.resize(
        labeled_img,
        (resize_factor * labeled_img.shape[1], resize_factor * labeled_img.shape[0]),
    )
    # add object label to image
    for obj_id in trajectory_timestep["objects"]:
        if obj_id not in objects_to_omit and obj_id != 0:

            id = obj_id
            if class_labels:
                id = trajectory_timestep["objects"][obj_id]["class_id"] #object_to_class[obj_id]
            cv2.putText(
                resized_img,
                str(id),
                tuple(
                    (10 * trajectory_timestep["objects"][obj_id]["centroid"]).astype(
                        int
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
    # write file
    cv2.imwrite(save_name, resized_img)
    return resized_img


def draw_raw_game_frame(obs, timestep):
    """Draw raw game frame.
    """
    outpath = "{}/raw_game_frames".format(FLAGS.experiment_outpath)
    filename = '{}/{}-{}.png'.format(outpath, FLAGS.game_name, timestep)
    if not os.path.exists(outpath): os.makedirs(outpath)
    img = Image.fromarray(obs)
    img.save(filename)

def draw_color_image(
    trajectory_timestep,
    label_to_hue,
    filename,
    add_labels=True,
    resize_factor=10,
    objects_to_omit=[],
    random_action=False,
    world_frozen=False,
    agent_frozen=False,
    take_none_action=False,
    controller_error_bars=True,
    controller_error_deltas=({},),
    planner_info={},
    rules_info=[],
    poi_info={},
    effects_in_timestep=[],
    conditions_in_timestep=[],
    object_classes={},
    game_desc={},
    grapher=None,
    imagined_non_empty_states=[],
    timestep=-1,
    sprite_cache={}
):
    """Recreate image with colored object identification.

    Args:
        trajectory_timestep (dict): object labels associated to object informative dictionary.
        label_to_hue (ndarray): map from object label to hue color value.
        filename (str): image output filename.

    Returns:
        ndarray: 3D array that contains an image.
    -----
    TODO(JP): parameter setting is a big mess. We should use kwargs to avoid declaring each parameter.
    """
    outpath = "/"
    outpath = outpath.join(filename.split("/")[:-1])
    if not os.path.exists(outpath):
        os.makedirs(outpath)

    width = trajectory_timestep["width"]
    height = trajectory_timestep["height"]
    perception_timestep = trajectory_timestep["timestep"] - 1
    IMG_WIDTH_PADDING_FACTOR = 1.5
    padding_size = int(IMG_WIDTH_PADDING_FACTOR * width)
    padding_dimensions = ((0 ,10), (0, padding_size))

    imagined_colored_segmented_img = np.zeros((height, width), dtype=np.uint8)
    imagined_colored_segmented_img = np.pad(imagined_colored_segmented_img, padding_dimensions, 'constant', constant_values=(0))

    imagined_state = None
    for state in imagined_non_empty_states:
        if state["timestep"] - 1 == perception_timestep:
            imagined_state = state
            break

    # Draw imagined state
    if imagined_state:
        for obj_id, obj in imagined_state["instances"].iteritems():
            imagined_tmp = np.zeros((height, width), dtype=np.int32)
            screen_shape = imagined_tmp.shape
            imagined_tmp = np.pad(imagined_tmp, padding_dimensions, 'constant', constant_values=(0))
            _x, _y = obj["position"]
            _, _, w, h = obj["dirtyrect"] # (x,y) are in VGDL grid coordinates which operates in different coordinate system.
            x, y = position_from_grid_to_opencv(_x, _y, screen_shape[1], screen_shape[0])
            start_point = (int(_x - w/2.), int(y - h/2.))
            end_point =  (int(_x + ceil(w/2.)), int(y + ceil(h/2.)))
            class_id = int(obj["name"])
            thickness = -1
            imagined_tmp = cv2.rectangle(
                img=imagined_tmp,
                pt1=start_point,
                pt2=end_point,
                color=label_to_hue[class_id],
                thickness=thickness,
            )
            imagined_colored_segmented_img += np.uint8(
                label_to_hue[class_id] * imagined_tmp / 255
            )

    # Draw Imagined Frame
    one_ch = 255 * np.ones_like(imagined_colored_segmented_img)
    value_ch = 255 * np.zeros_like(imagined_colored_segmented_img)
    value_ch[np.where(imagined_colored_segmented_img > 0)] = 1
    imagined_labeled_img = cv2.merge([imagined_colored_segmented_img, one_ch , one_ch * value_ch])
    imagined_labeled_img = cv2.cvtColor(imagined_labeled_img, cv2.COLOR_HSV2BGR)

    colored_segmented_img = np.zeros((height, width), dtype=np.uint8)
    colored_segmented_img = np.pad(colored_segmented_img, padding_dimensions, 'constant', constant_values=(0))

    # Draw game state
    for obj_id in trajectory_timestep["objects"].keys():
        obj = trajectory_timestep["objects"][obj_id]
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        tmp = create_segmented_image(bb, sprite, height, width)
        # tmp = np.copy(trajectory_timestep["objects"][obj_id]["segmented_image"])
        tmp = np.pad(tmp, padding_dimensions, 'constant', constant_values=(0))
        class_id = int(trajectory_timestep["objects"][obj_id]["class_id"])
        colored_segmented_img += np.uint8(label_to_hue[class_id] * tmp / 255)

    # Draw Objects Frame
    one_ch = 255 * np.ones_like(colored_segmented_img)
    value_ch = 255 * np.zeros_like(colored_segmented_img)
    value_ch[np.where(colored_segmented_img > 0)] = 1
    labeled_img = cv2.merge([colored_segmented_img, one_ch, one_ch*value_ch])
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)

    # NOTE(JP): I think this is deprecated but I'm not sure.
    # Delete omitted objects
    # for obj_id in objects_to_omit:
    #     if obj_id in trajectory_timestep["objects"]:
    #         labeled_img[
    #             np.where(trajectory_timestep["objects"][obj_id]["segmented_image"] != 0)
    #         ] = 0

    # Overlay imagined states over game state
    alpha = .25
    cv2.addWeighted(
        imagined_labeled_img,
        alpha, labeled_img, 1 - alpha, 0, labeled_img
    )

    # NOTE(JP):
    # This section slows everything down. Set add_labels to False and
    # resize_factor to 1, to speed up.
    resized_img = cv2.resize(
        labeled_img,
        (resize_factor * labeled_img.shape[1], resize_factor * labeled_img.shape[0]),
    )

    # Draw Debugging tools
    # -----
    draw_logs(
        resized_img,
        resize_factor,
        trajectory_timestep,
        planner_info=planner_info,
        rules_info=rules_info,
        poi_info=poi_info,
        effects_in_timestep=effects_in_timestep,
        conditions_in_timestep=conditions_in_timestep,
        object_classes=object_classes,
        grapher=grapher,
    )

    draw_controller_labels(resized_img, resize_factor, trajectory_timestep, game_desc)

    if add_labels:
        draw_object_labels(resized_img, resize_factor, trajectory_timestep)

    if controller_error_bars:
        draw_controller_error_bars(resized_img, resize_factor, trajectory_timestep, controller_error_deltas)

    if random_action:
        draw_text_banner(resized_img, resize_factor, "RANDOM ACTIONS")

    if world_frozen:
        draw_text_banner(resized_img, resize_factor, "WORLD FROZEN")

    if agent_frozen:
        draw_text_banner(resized_img, resize_factor, "AGENT FROZEN")

    if take_none_action:
        draw_text_banner(resized_img, resize_factor, "TAKE NONE ACTION")

    # write file
    cv2.imwrite(filename, resized_img)
    return resized_img

def draw_img_with_overlayed_sah(
    img,
    trajectory_timestep,
    label_to_hue,
    filename,
    add_labels=True,
    resize_factor=10,
    objects_to_omit=[],
    random_action=False,
    world_frozen=False,
    agent_frozen=False,
    take_none_action=False,
    controller_error_bars=True,
    controller_error_deltas=({},),
    planner_info={},
    rules_info=[],
    poi_info={},
    effects_in_timestep=[],
    conditions_in_timestep=[],
    object_classes={},
    game_desc={},
    grapher=None,
    imagined_non_empty_states=[],
    timestep=-1,
    sprite_cache={}
):
    """Recreate image with colored object identification.
    Args:
        trajectory_timestep (dict): object labels associated to object informative dictionary.
        label_to_hue (ndarray): map from object label to hue color value.
        filename (str): image output filename.
    Returns:
        ndarray: 3D array that contains an image.
    -----
    TODO(JP): parameter setting is a big mess. We should use kwargs to avoid declaring each parameter.
    """
    outpath = "/"
    outpath = outpath.join(filename.split("/")[:-1])
    if not os.path.exists(outpath):
        os.makedirs(outpath)

    width = trajectory_timestep["width"]
    height = trajectory_timestep["height"]
    perception_timestep = trajectory_timestep["timestep"] - 1

    colored_segmented_img = np.zeros((height, width), dtype=np.uint8)

    # Draw game state
    for obj_id in trajectory_timestep["objects"].keys():
        obj = trajectory_timestep["objects"][obj_id]
        bb = obj["bounding_box"]
        sprite = sprite_cache[obj["sprite_hash"]]
        tmp = create_segmented_image(bb, sprite, height, width)
        # tmp = np.copy(trajectory_timestep["objects"][obj_id]["segmented_image"])
        class_id = int(trajectory_timestep["objects"][obj_id]["class_id"])
        colored_segmented_img += np.uint8(label_to_hue[class_id] * tmp / 255)

    one_ch = 255 * np.ones_like(colored_segmented_img)
    value_ch = 255 * np.zeros_like(colored_segmented_img)
    value_ch[np.where(colored_segmented_img > 0)] = 1
    labeled_img = cv2.merge([colored_segmented_img, one_ch, one_ch*value_ch])
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)


    # Overlay game state over decoded state
    # ---
    # NOTE(JP): It's easier to see the things that are not present in the decoded state but are
    # present in the game state.

    # alpha = .25
    # cv2.addWeighted(
    #     img,
    #     alpha, labeled_img, 1 - alpha, 0, labeled_img
    # )

    # Overlay decoded states over game state
    # ---
    # NOTE(JP): It's easier to see the things that are not present in the game but are
    # present in the decode state.

    alpha = .25
    cv2.addWeighted(
        labeled_img,
        alpha, img, 1 - alpha, 0, labeled_img
    )


    # NOTE(JP):
    # This section slows everything down. Set add_labels to False and
    # resize_factor to 1, to speed up.
    resize_factor = 5
    resized_img = cv2.resize(
        labeled_img,
        (resize_factor * labeled_img.shape[1], resize_factor * labeled_img.shape[0]),
    )

    cv2.imwrite(filename, resized_img)
    return resized_img


def save_images_with_class(
    trajectory, label_to_hue, game_name, outpath, class_labels=False, objects_to_omit=[]
):
    """
    DEPRECATED: Not working.
    """
    new_imgs = []
    # print "Saving a trajectory out to {}".format(outpath)
    for i in range(len(trajectory)):
        new_imgs.append(
            draw_color_image(
                trajectory_timestep=trajectory[i],
                label_to_hue=label_to_hue,
                filename="{}/{}_{}.png".format(outpath, game_name, i),
                add_labels=True,
                objects_to_omit=objects_to_omit,
            )
        )

def _infer_background(img):
    """Infer the color of the background of an image.

    Args:
        img (ndarray): 3D array that contains an image.

    Returns:
        tuple: RGB values of background color.
    """
    # find the most common color in image
    a2D = img.reshape(-1, img.shape[-1])
    col_range = (256, 256, 256)  # generically : a2D.max(0)+1
    a1D = np.ravel_multi_index(a2D.T, col_range)
    most_common_color = np.unravel_index(np.bincount(a1D).argmax(), col_range)
    return most_common_color


def convert_xy(x, y, max_x, max_y):
    """Rescale coordinates to VGDL grid.
    """
    assert x < max_x
    assert y < max_y
    new_x = x - max_x / 2.
    new_y = (max_y - y) - max_y / 2.
    return np.array((new_x, new_y))

def position_from_grid_to_opencv(x, y, max_x, max_y):
    new_y = max_y - y
    return np.array((x, new_y))

def display(img):
    cv2.imshow("tmp", img)
    if cv2.waitKey(0) & 0xFF == ord("q"):
        cv2.destroyAllWindows()

# TODO(JP): delete this function from everywhere
def get_segmented_image(bounding_box, cropped_image, img_w, img_h):
    """DEPRECATED

    Draw cropped image in position specified by bounding box in full size frame.

    Args:
        bounding_box (tuple): bounding box with information about where to draw
            cropped_image.
        cropped_image (ndarray): 2D array with image to be drawn.
        img_w (int): width of output image.
        img_h (int): height of output image.

    Returns:
        ndarray: 2D with segmented image.
        tuple: new bounding box
    """
    # if bounding_box == (213, 129, 2, 2):
    #     embed()
    # HACK(GENERAL: Hard coding - Screen Size)
    PADDING = 800
    padded_segmented_image = np.zeros([img_h + 2 * PADDING, img_w + 2 * PADDING])
    x, y, w, h = bounding_box
    padded_segmented_image[y+PADDING:y+h+PADDING, x+PADDING:x+w+PADDING] = cropped_image
    segmented_image = padded_segmented_image[PADDING: img_h + PADDING, PADDING: img_w + PADDING]

    if x < 0 and x + w >= 0:
        x = 0
        w -= (0 - x)
    if x < img_w and x + w >= img_w:
        w -= (x + w - img_w)
    if y < 0 and y + h >= 0:
        y = 0
        h -= (0 - y)
    if y < img_h and y + h >= img_h:
        h -= (y + h - img_h)

    in_image = (x >= 0) and (x + w < img_w) and (y >= 0) and (y + h < img_h)
    if not in_image:
        # logging.info("NOT IN IMAGE: {}, img_w: {}, img_h: {}".format(bounding_box, img_w, img_h))
        return None, None

    return segmented_image, (x, y, w, h)


def create_segmented_image(bounding_box, sprite, img_h, img_w):
    """
    We are drawing objects that are completely inside of the frame, but we want to
    be able to paint object fragments in the image.
    """
    new_image = np.zeros([img_h, img_w])
    _sprite = np.copy(sprite)
    x, y, w, h = bounding_box

    # Completely out of frame
    if (x < 0 and x + w < 0) or (x >= img_w):
        return new_image
    if (y < 0 and y + h < 0) or (y >= img_h):
        return new_image

    if x < 0 and x + w >= 0:
        not_in_image = 0 - x
        sprite = sprite[:,not_in_image:]
        x = 0
    elif x < img_w and x + w > img_w:
        not_in_image = img_w - (x + w)
        sprite = sprite[:, :not_in_image]
        w = w + not_in_image
    if y < 0 and y + h >= 0:
        not_in_image = 0 - y
        sprite = sprite[not_in_image:, :]
        y = 0
    elif y < img_h and y + h > img_h:
        not_in_image = img_h - (y + h)
        sprite = sprite[:not_in_image, :]
        h = h + not_in_image

    if (h, w) != sprite.shape:
        return new_image

    # Draw the sprite in new image
    new_image[
        y: y + h,
        x: x + w
    ] = sprite

    return new_image

def get_bounding_box_inside_image(bounding_box, img_h, img_w):
    """
    TODO(JP): What are we doing when the object is completley outside of the frame.
    """
    x, y, w, h = bounding_box
    if x < 0 and x + w >= 0:
        w = x + w
        x = 0
    if x < img_w and x + w > img_w:
        w = w + (img_w - (x + w))
    if y < 0 and y + h >= 0:
        y = y + h
        y = 0
    if y < img_h and y + h > img_h:
        h = h + (img_h - (y + h))

    return (x, y, w, h)


"""
Process contours
This procedure is used for decomposing big objects into smaller building blocks.
----------
    # for a square
    >>> process_contour(cnt)
    [
        [0,0],
        [0,1],
        [1,0],
        [1,1]
    ]

TODO: move to a new file.
"""


def process_contour(cnt, img):
    """Align, reduce and expand points for custom grid.

    Args:
        cnt (ndarray): 2D array that contains points that outline contour of a shape
            in an image.

    Returns:
        ndarray:  2D array that contains points that will be used to build a custom grid.

    """
    aligned_cnt = align_contour(cnt)
    reduced_cnt = reduce_contour(aligned_cnt)
    contour_for_grid = complement_contour(reduced_cnt, img)
    return contour_for_grid

def reduce_contour(cnt):
    """Collapse points that are very close in 2D plane.
    """
    ret = []
    num_points = cnt.shape[0]
    taken = np.full((num_points), False, dtype=bool)
    for i in range(num_points):
        if not taken[i]:
            count = 1
            point = [cnt[i][0][0], cnt[i][0][1]]
            taken[i] = True
            for j in range(i + 1, num_points):
                dist = np.linalg.norm(cnt[i][0] - cnt[j][0])
                if dist < 5:
                    point[0] += cnt[j][0][0]
                    point[1] += cnt[j][0][1]
                    count += 1
                    taken[j] = True
            point[0] /= count
            point[1] /= count
            ret.append((point[0], point[1]))
    return np.array(ret)


def align_contour(cnt):
    """Along each axis join the points that are close.
    """
    num_points = cnt.shape[0]
    for k in range(2):
        taken = np.full((num_points), False, dtype=bool)
        for i in range(num_points):
            replace = set()
            if not taken[i]:
                count = 1
                point = cnt[i][0][k]
                taken[i] = True
                for j in range(i + 1, num_points):
                    dist = abs(cnt[i][0][k] - cnt[j][0][k])
                    if dist < 4:
                        point += cnt[j][0][k]
                        count += 1
                        taken[j] = True
                        replace.add(j)
                        replace.add(i)
                point /= count
                for idx in replace:
                    cnt[idx][0][k] = point
    return cnt


def complement_contour(cnt, img):
    """Add complementary points.
    """
    x = set(cnt[:, 0])
    y = set(cnt[:, 1])
    min_x = min(x)
    min_y = min(y)
    max_x = max(x)
    max_y = max(y)
    frame_x = img.shape[0]
    frame_y = img.shape[1]
    comp_points = set()

    comp_points.add((0, 0))
    comp_points.add((0, frame_y))
    comp_points.add((frame_x, 0))
    comp_points.add((frame_x, frame_y))

    for x, y in cnt:
        comp_points.add((x, min_y))
        comp_points.add((min_x, y))
        comp_points.add((x, max_y))
        comp_points.add((max_x, y))

        comp_points.add((x, 0))
        comp_points.add((0, y))
        comp_points.add((x, frame_y))
        comp_points.add((frame_x, y))

    return np.vstack((cnt, list(comp_points)))


def fill_percentage(img, color):
    """Returns color-fill percentage for image.

    Args:
        img (ndarray): 3D array that represents an image.
        color (tuple): RGB code.

    Returns:
        float: 100-base percentage.
    """
    tmp = cv2.inRange(img, np.array(color), np.array(color))
    color_pixel_count = cv2.countNonZero(tmp)
    total_pixel_count = img.shape[0] * img.shape[1]
    fill_perc = (color_pixel_count * 1.0 / total_pixel_count) * 100.0
    return fill_perc


def count_empty_pixels(img, color):
    """Returns the count of empty pixels in segmented image.

    Args:
        img (ndarray): 3D array that represents an image.
        color (tuple): RGB code.

    Returns:
        int: number of empty pixels in image
    """
    tmp = cv2.inRange(img, np.array(color), np.array(color))
    color_pixel_count = cv2.countNonZero(tmp)
    total_pixel_count = img.shape[0] * img.shape[1]
    empty_pixel_count = total_pixel_count - color_pixel_count
    return empty_pixel_count


def get_roi(img, bb):
    """Crop bounding box from image.

    Args:
        img (ndarray): 3D array that represents an image.
        bb ([type]): [description]

    Returns:
        [type]: [description]
    """
    return img[int(bb[1]) : int(bb[1] + bb[3]), int(bb[0]) : int(bb[0] + bb[2])]


def contains(bb, point):
    """Verify if point is contained in bounding box.

    Args:
        bb (tuple): bounding box.
        point (ndarray): point coordinates.

    Returns:
        bool: True, if bb contains point. False otherwise.
    """
    contained = (
        bb[0] + bb[2] >= point[0]
        and point[0] >= bb[0]
        and bb[1] + bb[3] >= point[1]
        and point[1] >= bb[1]
    )
    return contained


def overlap(bb, other):
    """Verify if bb overlaps with another bounding box.

    Args:
        bb (tuple): bounding box.
        other (tuple): bounding box.

    Returns:
        bool: True, if bounding boxes overlap. False otherwise.
    """
    overlap = (
        bb[0] + bb[2] - 1 > other[0]
        and other[0] + other[2] - 1 > bb[0]
        and bb[1] + bb[3] - 1 > other[1]
        and other[1] + other[3] - 1 > bb[1]
    )
    return overlap


def find_building_blocks(img, color):
    """Get bounding boxes for building blocks that compose original object.

    Returns:
        list: bounding boxes for building blocks.
    -----
    NOTE: internal functions can be moved to another file (image_processing.py).
    """

    def verify_bb(bb, other):
        """Verify that bb is not contained nor overlap by more than 1 with other bb
        """
        discard = False
        discard |= overlap(bb, other)
        corner1 = (other[0], other[1])
        corner2 = (other[0] + other[2] - 1, other[1] + other[3] - 1)
        discard |= contains(bb, corner1) and contains(bb, corner2)
        return discard

    def get_external_contours(img):
        img2gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(
            img2gray, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    def gen_candidate_building_blocks(contour_for_grid, im):
        """Get candidate building blocks bounding boxes.
        """
        MIN_SIZE = 4
        MIN_AREA = 4
        MIN_FILL = 87
        # create custom grid
        x = np.array(sorted(list(set(contour_for_grid[:, 0]))))
        y = np.array(sorted(list(set(contour_for_grid[:, 1]))))

        xx, yy = np.meshgrid(x, y, indexing="xy")
        x_range = range(2,len(x)+2)
        y_range = range(2,len(y)+2)

        rectangles = set()
        possible_rectangles = set()  # debug

        for x_cord in range(x.shape[0]):
            for y_cord in range(y.shape[0]):
                for x_w in x_range:
                    for y_w in y_range:
                        elem = np.dstack([xx, yy])[x_cord : x_cord + x_w, y_cord : y_cord + y_w, :]
                        rect = elem.reshape(elem.shape[0]*elem.shape[1], 2)
                        bb = cv2.boundingRect(rect)
                        area = bb[2] * bb[3]
                        # _img_ = np.copy(im) # DEBUG
                        # _x, _y, _w, _h = bb
                        # cv2.rectangle(_img_, (_x, _y), (_x+_w, _y+_h), (0, 0, 255), 2)
                        # display(_img_)
                        # embed()

                        if bb[2] <= MIN_SIZE: continue
                        if bb[0] + bb[2] > img.shape[1] * 1.05: continue # img.shape[1] contains x-length
                        if bb[3] <= MIN_SIZE: continue
                        if bb[1] + bb[3] > img.shape[0] * 1.05: continue # img.shape[0] contains y-length

                        if area <= MIN_AREA: continue
                        possible_rectangles.add(bb)
                        roi = get_roi(img, bb)
                        fill_perc = fill_percentage(roi, color)
                        if fill_perc <= MIN_FILL: continue
                        empty_pixel_count = count_empty_pixels(roi, color)
                        max_empty_space = (roi.shape[0] + roi.shape[1])
                        if empty_pixel_count >= max_empty_space: continue
                        info = (bb, fill_perc, area)
                        rectangles.add(info)

        candidates = list(rectangles)
        candidates.sort(key=lambda x: (x[2], x[1]), reverse=True)
        return candidates

    def reduce_candidates(candidates):
        # print "*"*75
        # 1st round
        candidates_95_up = [r for r in candidates if r[1] > 95]
        candidates_95_up.sort(key=lambda x: (x[2], x[1]), reverse=True)

        # Reduce building blocks
        output = []
        out = True # TODO(JP): this logic is weird.
        for index, candidate in enumerate(candidates_95_up):
            # add first element
            if index == 0:
                # print candidate
                output.append(candidate[0])
                continue
            # verify that new element
            for bb in output:
                out = verify_bb(bb, candidate[0])
                if out:
                    break
            if out:
                continue
            else:
                # print candidate
                output.append(candidate[0])

        for index, candidate in enumerate(candidates):
            # verify that new element
            for bb in output:
                out = verify_bb(bb, candidate[0])
                if out:
                    break
            if out:
                continue
            else:
                # print candidate
                output.append(candidate[0])
        # print "*"*75
        return output

    external_contour = get_external_contours(img)
    contour_for_grid = process_contour(external_contour[0], img)
    # NOTE(JP): DEBUG
    # _img_ = np.copy(img)
    # dim1, dim2 = contour_for_grid.shape
    # _contour_for_grid_ = contour_for_grid.reshape(dim1,1,dim2)
    # cv2.drawContours(_img_, _contour_for_grid_, -1, (0,255,0), 3)
    # display(_img_)
    # embed()
    candidates = gen_candidate_building_blocks(contour_for_grid, img)
    building_blocks = reduce_candidates(candidates)
    return building_blocks


# Test
# ----------

if __name__ == "__main__":
    for game_idx in range(len(game_names)):
        imgs = open_gif(gif_filename.format(game_names[game_idx]))
        bg = infer_background(imgs)
        for n, img in enumerate(imgs):
            masked_img = mask_img(img, bg)
            parse_img(
                img=masked_img,
                save_name="perception/tmp/instances/{}_{}.png".format(
                    game_names[game_idx], n
                ),
            )
