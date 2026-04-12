import cv2
import numpy as np
from matplotlib import pyplot as plt
import os
from IPython import embed
from collections import defaultdict
from utils import listdir, bgr_to_hsv
from copy import deepcopy
# HACK(GENERAL: Hard coding - Screen size)
image_size = '160'#'1280'
outer_path = 'frames_and_filters_{}'.format(image_size)
filter_dir = 'filters'
frame_dir = 'frames'

frame_dir = outer_path + '/' + frame_dir
filter_dir = outer_path + '/' + filter_dir

method = cv2.TM_CCOEFF_NORMED
MAX_INSTANCES_IN_SCENE = 20


def get_dominant_colors(image_dir, image_name, n_colors=2):
    img = cv2.imread('{}/{}'.format(image_dir, image_name))
    pixels = np.float32(img.reshape(-1, 3))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, .1)
    flags = cv2.KMEANS_RANDOM_CENTERS

    _, labels, palette = cv2.kmeans(pixels, n_colors, None, criteria, 10, flags)
    _, counts = np.unique(labels, return_counts=True)

    ## remove near-black colors:
    logical_index = [bgr_to_hsv(*p)[2]>50 for p in palette]
    palette, counts = palette[logical_index], counts[logical_index]

    if len(palette)>0:
        dominant = palette[np.argmax(counts)]
        dominant = tuple(int(round(c)) for c in dominant)
    else:
        dominant = (250,250,250)

    return dominant


## Populate list of template colors once
template_colors = {}
for template in listdir(filter_dir):
    template_colors[template] = get_dominant_colors(filter_dir, template)


def get_template_color(template_name):
    if template_name in template_colors:
        return template_colors[template_name]
    else:
        return (250,250,250)


## Templates vary in their detectability. These need some tuning
threshold_modifiers = defaultdict(lambda:0)
modifiers = [('base.png', -.2),
             ('bullet.png', 0)]
for pair in modifiers:
    threshold_modifiers[pair[0]] = pair[1]


def filter_specific_threshold(threshold, template_name):
    # if 'alien' in template_name:
        # return threshold - .2
    if 'bullet' in template_name:
        return threshold + .1
    return threshold + threshold_modifiers[template_name]


def parse_frames(threshold, use_colors=True):
    for frame_name in listdir(frame_dir):
        parse_frame_from_file(frame_name, frame_dir, threshold, use_colors)


def parse_frame_from_file(frame_name, frame_dir, threshold, use_colors=True):
    try:
        image = cv2.imread('{}/{}'.format(frame_dir, frame_name))
        original_image = cv2.imread('{}/{}'.format(frame_dir, frame_name))

        if not use_colors:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    except:
        logging.info("error reading image")
        embed()
    return parse_frame(image, threshold, frame_name, use_colors)

def find_shape_matches_modified(image, shape, threshold):
    template, template_name = shape.mask, shape.name
    original_image = deepcopy(image)
    # location_dict = defaultdict(lambda: [])

    # template = cv2.imread(template_filename)
    w, h = template.shape[:2][::-1]

    res = cv2.matchTemplate(image, template, method) ## change img_rgb to img_gray if you don't want color match
    crossed_threshold_booleans = res >= filter_specific_threshold(
        threshold, template_name)
    loc = np.where(crossed_threshold_booleans)

    for pt in zip(*loc[::-1]):
        try:
            cv2.rectangle(original_image, pt, (pt[0] + w, pt[1] + h), get_template_color(template_name), 2)
            cv2.imwrite('generic_parse_{}_{}_{}.png'.format(template_name,
                image_size, threshold), original_image)
        except:
            logging.info("problem with {}, {}".format(template_name, pt))
            embed()

    return crossed_threshold_booleans

def parse_frame(image, threshold, frame_name, use_colors=True):
    # embed()

    original_image = deepcopy(image)
    location_dict = defaultdict(lambda: [])
    # logging.info("in parse frame")
    for template_name in listdir(filter_dir):
        template_filename = filter_dir+'/'+template_name

        if use_colors:
            template = cv2.imread(template_filename)
            w, h = template.shape[:2][::-1]
        else:
            template = cv2.imread(template_filename, 0)
            w, h = template.shape[::-1]
        cv2.imwrite('{}'.format(template_name), template)
        cv2.imwrite('{}.png'.format(frame_name), image)
        # embed()
        try:
            res = cv2.matchTemplate(image, template, method) ## change img_rgb to img_gray if you don't want color match
            loc = np.where( res >= filter_specific_threshold(threshold, template_name))
            logging.info(loc)

            for pt in zip(*loc[::-1]):
                location_dict[template_name].append(pt)
                # location_dict[pt].append((template_name, res[pt]))
                try:
                    cv2.rectangle(original_image, pt, (pt[0] + w, pt[1] + h), get_template_color(template_name), 2)
                except:
                    logging.info("problem with {}, {}".format(template_name, pt))
                    embed()

            cv2.imwrite('{}_{}_{}_{}.png'.format(frame_name, image_size, threshold, str(use_colors)[0]), original_image)
        except:
            logging.info("matching {} to {} failed, likely due to sizes or np.where(): {}, {}".format(template_name, frame_name, np.shape(template), np.shape(image)))
            embed()

    return location_dict


# embed()
# parse_frames(.6, use_colors=True)
