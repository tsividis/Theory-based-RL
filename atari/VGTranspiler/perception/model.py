from __future__ import division
from hyperparameters import Hyperparameters
from IPython import embed
from collections import defaultdict
from PIL import Image, ImageFont, ImageDraw, ImageEnhance
from scipy.ndimage.measurements import label as scipy_label
from scipy.signal import correlate
from utils import scale_image, listdir
import cv2
import imageio
import itertools
import numpy as np


DEBUG = True
# HACK(GENERAL: Hard coding - Screen size)
image_size = '160'  # '1280'
outer_path = 'frames_and_filters_{}'.format(image_size)
filter_dir = 'filters'
frame_dir = 'frames'

frame_dir = outer_path + '/' + frame_dir
filter_dir = outer_path + '/' + filter_dir


# unique_template_colors = {}
# shapes = []


class Parse:
    """
    A collection of shapes with positions over time.
    """

    def __init__(self):
        self.single_shape_parses = []

    def add_single_shape_parse(self, single_shape_parse):
        """
        Parameters
        ----------
        single_shape_parse : SingleShapeParse
        """
        self.single_shape_parses.append(single_shape_parse)

    def merge_ids(self, ssp1, ssp2):
        """
        Parameters
        ----------
        ssp1 : SingleShapeParse
        ssp2 : SingleShapeParse
        """
        new_id = min(ssp1.ssp_id, ssp2.ssp_id)
        old_id = max(ssp1.ssp_id, ssp2.ssp_id)
        for ssp in self.single_shape_parses + [ssp1, ssp2]:
            if ssp.ssp_id == old_id:
                ssp.ssp_id = new_id

    def impute_trajectories(self):
        """
        """
        # For each ssp, if there is some other ssp with the same id that
        # starts after the first ssp, impute the first ssp so that it
        # extends through the gap until the second ssp appears.
        # Make sure to find the *soonest* subsequent ssp because there
        # may be multiple.
        for ssp1 in self.single_shape_parses:
            soonest_subsequent_ssp = None
            soonest_start = np.inf
            for ssp2 in self.single_shape_parses:
                if ssp1 == ssp2:
                    continue
                if (ssp1.ssp_id == ssp2.ssp_id) and \
                    (ssp2.start_time >= ssp1.end_time) and \
                        (ssp2.start_time < soonest_start):
                    soonest_subsequent_ssp = ssp2
                    soonest_start = ssp2.start_time
            if soonest_subsequent_ssp is not None:
                # logging.info("extending {} by {}".format(ssp1.ssp_id, soonest_start-ssp1.end_time))
                impute_value = ssp1.trajectory[ssp1.end_time-1]
                assert impute_value is not None
                for t in range(ssp1.end_time, soonest_start):
                    ssp1.trajectory[t] = impute_value

    def visualize(self, img_trajectory, scale=5):
        for ssp in self.single_shape_parses:
            img_trajectory = ssp.visualize(img_trajectory, scale=scale)
        return img_trajectory

    @staticmethod
    def visualize(single_shape_parses, img_trajectory, scale=5):
        video = []
        for t, img in enumerate(img_trajectory):
            img = scale_image(img, scale)

            img = Image.fromarray(img, "RGB").convert("RGBA")
            for shape_parse in single_shape_parses:
                pos = shape_parse.trajectory[t]
                if pos is None:
                    continue

                overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)

                min_r, min_c = pos
                max_r, max_c = np.add(shape_parse.shape.mask.shape, pos)
                dims = ((min_c * scale, min_r * scale),
                        (max_c * scale, max_r * scale))
                draw.rectangle(dims, fill=(0, 0, 0, 0),
                               outline='white', width=2)

                try:
                    font = ImageFont.truetype(
                        "/System/Library/Fonts/keyboard.ttf", 12)
                except OSError:
                    font = None
                # draw.text((dims[0][0]+2, dims[0][1]+2), "{}".format(shape_parse.ssp_id),
                #           fill=shape_parse.shape.contrast_color, font=font)
                draw.text((dims[0][0]+2, dims[0][1]+2), "{}".format(shape_parse.ssp_id),
                          fill='white', font=font)
                img = Image.alpha_composite(img, overlay)

            img = img.convert("RGB")
            video.append(np.asarray(img))
        return video

    def write_video(self, img_trajectory, outfile, scale=5):
        video = self.visualize(self.single_shape_parses,
                               img_trajectory, scale=scale)
        imageio.mimsave(outfile, video)
        logging.info("Wrote out to {}".format(outfile))


class SingleShapeParse:
    """
    Parameters
    ----------
    shape : Shape
    trajectory : [ (int, int) or None ]
    """
    id_counter = itertools.count()

    def __init__(self, shape, trajectory, xy_trajectory):
        self.shape = shape
        self.trajectory = trajectory
        self.xy_trajectory = xy_trajectory
        logging.info('xy_trajectory:', xy_trajectory)
        self.ssp_id = next(SingleShapeParse.id_counter)

    @property
    def start_time(self):
        for t, pos in enumerate(self.trajectory):
            if pos is not None:
                return t
        raise Exception("Empty trajectory")

    @property
    def end_time(self):
        for t in range(self.start_time, len(self.trajectory)):
            if self.trajectory[t] is None:
                return t
        return len(self.trajectory)

    def visualize(self, img_trajectory, scale=5):
        return Parse.visualize([self], img_trajectory, scale=scale)

    def write_video(self, img_trajectory, outfile, scale=5):
        video = self.visualize(img_trajectory, scale=scale)
        imageio.mimsave(outfile, video)
        logging.info("Wrote out to {}".format(outfile))


class Shape:
    """
    Parameters
    ----------
    mask : np.ndarray
    color : (float,float,float)
    """

    def __init__(self, mask, full_mask, color, name=None):
        assert len(mask.shape) == 2
        assert len(color) == 3
        self.mask = mask
        self.full_mask = full_mask
        self.color = color
        self.name = name
        self.arr = np.zeros(mask.shape + (3,), dtype=np.uint8)
        self.arr[self.mask] = self.color
        self.height, self.width = self.mask.shape
        self._hash = hash((self.color, tuple(tuple(row) for row in self.mask)))

        if any(c > 150 for c in self.color):
            self.contrast_color = (0, 0, 0)
        else:
            self.contrast_color = (255, 255, 255)

    def visualize(self, outfile):
        padding = 2
        scale = 10

        img = np.zeros((self.height + 2*padding, self.width +
                        2*padding, 3), dtype=np.uint8)
        img[..., 0] = self.contrast_color[0]
        img[..., 1] = self.contrast_color[1]
        img[..., 2] = self.contrast_color[2]

        img[padding:-padding, padding:-padding][self.mask] = self.color
        img = scale_image(img, scale)

        imageio.imsave(outfile, img)
        logging.info("Wrote out to {}".format(outfile))

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return self._hash == other._hash


def run_parsing(trajectory, outdir):
    """
    Parameters
    ----------
    trajectory : [ np.ndarray ]

    Returns
    -------
    parse : Parse
    """

    # Initial parse
    parse = Parse()
    rounding = False
    reconcile = True

    # unique_colors_in_trajectory = get_unique_colors(trajectory)
    # unique_template_colors, shapes = filter_masks_by_color(unique_colors_in_trajectory, rounding=False, reconcile=False)

    # logging.info("unique colors in image: {}".format(unique_colors_in_trajectory))
    # logging.info("unique template colors before rounding: {}".format(unique_template_colors.keys()))

    # Round colors
    if rounding:
        trajectory = round_colors(trajectory)


    unique_colors = get_unique_colors(trajectory)
    unique_template_colors, shapes = filter_masks_by_color(unique_colors, rounding=rounding, reconcile=reconcile)
    logging.info("unique colors in image: {}".format(unique_colors))
    logging.info("unique template colors: {}".format(unique_template_colors.keys()))

    # embed()
    # Need to explain non-background pixels
    background = infer_background(trajectory)
    pixels_needing_explanation = [
        ((arr != background).sum(axis=2) > 0) for arr in trajectory]


    if DEBUG:
        imageio.mimsave('tmp/pnes0.gif', 255 *
                        np.array(pixels_needing_explanation).astype(np.uint8))

    # Find one shape, get its trajectory, and explain its pixels
    for i in range(Hyperparameters.max_shapes):
        # Find a shape
        logging.info('SHAPE NUMBER: {}'.format(i))
        # shape = select_shape_to_track(trajectory, pixels_needing_explanation, unique_colors)
        shape = select_shape_to_track_modified(trajectory, pixels_needing_explanation, shapes, unique_colors)
        if shape is None:
            break
        # import ipdb; ipdb.set_trace()
        # mask = np.ones((10, 12), dtype=bool)
        # mask[2:-2, 4:-4] = 0
        # shape = Shape(mask, debug_color)

        # if DEBUG:
            # shape.visualize('tmp/single_shape{}.png'.format(i))

        ## Continue here: Your single_shape_parse.xy_trajectory always has exactly the same location, for all objects and all frames.

        # Get single shape parse
        single_shape_parse = track_single_shape(
            shape, trajectory, pixels_needing_explanation)
        # embed()
        # Check whether this is a new shape or compatible (part of) an existing shape
        for previous_ssp in parse.single_shape_parses:
            if ssps_are_compatible(previous_ssp, single_shape_parse):
                parse.merge_ids(single_shape_parse, previous_ssp)

        # Update overall parse with new shape
        parse.add_single_shape_parse(single_shape_parse)
        if DEBUG:
            single_shape_parse.write_video(
                trajectory, 'tmp/single_shape_parse{}.gif'.format(i))

        # if len(set(single_shape_parse.xy_trajectory))>1:
            # embed()

        # Explain pixels
        pixels_needing_explanation = explain_pixels(
            single_shape_parse, pixels_needing_explanation)
        # Check if we're done
        if DEBUG:
            imageio.mimsave('tmp/pnes{}.gif'.format(i+1), 255 *
                            np.array(pixels_needing_explanation).astype(np.uint8))
        # embed()

        if pixels_sufficiently_explained(pixels_needing_explanation):
            break

    # Impute trajectories if a single shape seems to disappear and then appear again
    parse.impute_trajectories()

    if DEBUG:
        parse.write_video(trajectory, '{}/full_parse.gif'.format(outdir))
        # import ipdb
        # ipdb.set_trace()

    return parse


def round_colors(trajectory, factor=30.):
    rounded_trajectory = []

    for arr in trajectory:
        rounded_arr = np.uint8(np.int64(arr / factor) * factor)
        rounded_trajectory.append(rounded_arr)

    # logging.info(get_unique_colors(rounded_trajectory))
    # import ipdb; ipdb.set_trace()

    return rounded_trajectory

def select_shape_to_track_modified(trajectory, pixels_needing_explanation, shapes, unique_colors=None):
    """
    Get all possible shapes by connected components

    Parameters
    ----------
    trajectory : [ np.ndarray ]
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    shape : Shape
        Dimension 2.
    """

    # Select the best shape
    best_shape = None
    best_shape_score = -np.inf

    for shape in shapes:
        # Apply heuristics
        score = score_shape(shape, pixels_needing_explanation, trajectory)
        shape.visualize('tmp/scored_shapes_{}.png'.format(round(score,5)))
        if score > best_shape_score:
            best_shape = shape
            best_shape_score = score

    if best_shape is not None:
        best_shape.visualize('tmp/scored_shapes_best.png')
    return best_shape

def select_shape_to_track(trajectory, pixels_needing_explanation, unique_colors=None):
    """
    Get all possible shapes by connected components

    Parameters
    ----------
    trajectory : [ np.ndarray ]
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    shape : Shape
        Dimension 2.
    """

    shape_counts = defaultdict(int)


    ## for each color
    for color in unique_colors:
        color_traj = isolate_color_in_trajectory(trajectory, color)
        # imageio.mimsave("debug.gif", 255*np.uint8(color_traj))

        ## for each frame
        for i, (arr, pne) in enumerate(zip(color_traj, pixels_needing_explanation)):
            arr[~pne] = 0
            for j, shape_mask in enumerate(iter_connected_components(arr)):
                (min_r, min_c), (max_r, max_c) = mask_to_bounding_box(shape_mask)
                cropped_mask = shape_mask[min_r:max_r, min_c:max_c]
                shape = Shape(cropped_mask, color)
                shape_counts[shape] += 1
                # if color == (200, 200, 200):
                # shape.visualize("tmp/shapes/{}_{}_{}_{}.png".format(i,j, min_r, min_c))
                # logging.info("shape:", shape._hash)
                # logging.info("shape score:", score_shape(shape, pixels_needing_explanation, trajectory))
    # import ipdb; ipdb.set_trace()

    # Select the best shape
    best_shape = None
    best_shape_score = -np.inf
    for shape in shape_counts:
        if shape_counts[shape] < Hyperparameters.min_num_shape_occurences:
            continue
        # Apply heuristics
        score = score_shape(shape, pixels_needing_explanation, trajectory)
        if score > best_shape_score:
            best_shape = shape
            best_shape_score = score

    return best_shape


def track_single_shape_helper(frames, last_position, trajectory_dict, template_matches):
    """
    Parameters
    ----------
    frames : [ int ]
    last_position : (int, int)
    trajectory_dict : { int : (int, int) or None }
    template_matches : { int : np.ndarray }
    """
    for t in frames:
        # Nones propagate (for now)
        if last_position is None:
            trajectory_dict[t] = None
            continue

        # Find possible positions
        possible_positions = np.argwhere(template_matches[t])

        # Disappearance
        if len(possible_positions) == 0:
            last_position = None

        else:
            # Choose the one closest to the last position
            dists = (((possible_positions - last_position)**2)**0.5).sum(axis=1)
            idx = np.argmin(dists)
            # Too far
            traj = [trajectory_dict[i]
                    for i in range(min(trajectory_dict), max(trajectory_dict)+1)]
            if dists[idx] > get_expected_max_move_distance(traj):
                last_position = None
            else:
                last_position = possible_positions[idx].squeeze()

        trajectory_dict[t] = last_position


def get_expected_max_move_distance(trajectory, min_seen=5, mult_factor=1.1, add_factor=5):
    """
    Parameters
    ----------
    trajectory : [ (int, int) ]
    min_seen : int

    Returns
    -------
    emmd : float
    """
    trajectory = [p for p in trajectory if p is not None]
    if len(trajectory) < min_seen:
        return Hyperparameters.epsilon
    dist = (
        (np.subtract(trajectory[1:], trajectory[:-1])**2)**0.5).sum(axis=0).mean(axis=0)
    return dist * mult_factor + add_factor


def track_single_shape(shape, trajectory, pixels_needing_explanation):
    """
    Parameters
    ----------
    shape : Shape
    trajectory : [ np.ndarray ]
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    single_shape_parse : SingleShapeParse
    """
    template_matches = {}
    anchor_frame = None
    for t, (arr, pne) in enumerate(zip(trajectory, pixels_needing_explanation)):
        template_matches[t] = find_shape_matches(
            shape, arr, pne, unexplained_only=True)

        # If there's exactly one, then call this the anchor frame
        # It's likely to be an early frame.
        if anchor_frame is None and np.sum(template_matches[t]) >= 1:
            anchor_frame = t
            anchor_position = np.argwhere(template_matches[t])[0]

    if anchor_frame is None:
        import ipdb
        ipdb.set_trace()

    # for match in template_matches.values():
        # logging.info(np.where(match))

    # time step -> (int, int) or None
    trajectory_dict = {anchor_frame: anchor_position.squeeze()}

    # Find most likely positions going backwards from anchor
    frames = range(anchor_frame-1, -1, -1)
    track_single_shape_helper(frames, anchor_position,
                              trajectory_dict, template_matches)

    # Find most likely positions going forwards from anchor
    frames = range(anchor_frame+1, len(pixels_needing_explanation))
    track_single_shape_helper(frames, anchor_position,
                              trajectory_dict, template_matches)

    entity_trajectory = [trajectory_dict[t]
                         for t in range(len(pixels_needing_explanation))]
    xy_trajectory = [(trajectory[0].shape[1] - pos[0], trajectory[0].shape[0] - pos[1])
                     if pos is not None else None for pos in entity_trajectory]

    return SingleShapeParse(shape, entity_trajectory, xy_trajectory)


def explain_pixels(single_shape_parse, pixels_needing_explanation):
    """
    Parameters
    ----------
    single_shape_parse : SingleShapeParse
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    pixels_needing_explanation : [ np.ndarray ]
    """
    mask = single_shape_parse.shape.mask
    new_pixels_needing_explanation = []

    for pos, pne in zip(single_shape_parse.trajectory, pixels_needing_explanation):
        # if single_shape_parse.shape.name == 'Screen Shot 2020-03-30 at 1.22.10 PM.png':
            ## find a way to make an image of pne and the mask and the new pne.
            # embed()
        new_pne = pne.copy()
        if pos is not None:
            min_r, min_c = pos
            max_r, max_c = np.add(pos, mask.shape)
            new_pne[min_r:max_r, min_c:max_c][mask] = False
        new_pixels_needing_explanation.append(new_pne)
    return new_pixels_needing_explanation


def pixels_sufficiently_explained(pixels_needing_explanation):
    """
    Parameters
    ----------
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    done : bool
    """
    return np.sum(pixels_needing_explanation) == 0


def filter_masks_by_color(colors_in_game, rounding=False, reconcile=False):

    unique_template_colors = {}
    shapes = []
    for template_name in listdir(filter_dir):
        logging.info(template_name)
        template_filename = filter_dir+'/'+template_name
        template = cv2.imread(template_filename)
        rgb_template = cv2.cvtColor(template, cv2.COLOR_RGB2BGR)
        cv2.imwrite('tmp/templates/{}'.format(template_name), template)

        # embed()
        if rounding:
            rgb_template = round_colors([rgb_template])[0]

        unique_colors = get_unique_colors([rgb_template])

        if reconcile:
            reconciled_unique_colors = reconcile_color_differences(unique_colors, colors_in_game)
        else:
            reconciled_unique_colors = unique_colors

        unique_template_colors[tuple(reconciled_unique_colors)] = rgb_template

        if len(reconciled_unique_colors)>2:
            logging.info("found multiple colors in mask")
            embed()

        non_black_color = [c for c in reconciled_unique_colors if c!=(0,0,0)][0]
        mask = ((rgb_template != (0, 0, 0)).sum(axis=2) > 0)
        shapes.append(Shape(mask, rgb_template, non_black_color, template_name))

    return unique_template_colors, shapes

def reconcile_color_differences(color_list_1, color_list_2):
    ## returns a version of color_list_1 with colors that match their nearest neighbors in color_list_2
    color_list_1, color_list_2 = list(color_list_1), list(color_list_2)
    # embed()
    new_list = []
    for color_1 in color_list_1:
        best_match, min_distance = None, 1000000
        for color_2 in color_list_2:
            dist = (np.sum(np.abs((np.array(color_1, dtype='f') - np.array(color_2, dtype='f')))))
            # logging.info(color_1, color_2, dist)
            if dist < min_distance:
                best_match, min_distance = color_2, dist
        new_list.append(best_match)
        color_list_2.remove(best_match)
    return new_list


def iter_connected_components(binary_map):
    """
    Parameters
    ----------
    binary_map : np.ndarray

    Yields
    -------
    mask : np.ndarray
    """
    structure = np.ones((3, 3), dtype=np.int) ## defines a connected component as being anything that's up/down/left/right/diagonal within a 3x3 square

    masks = []

    output, num_components = scipy_label(binary_map, structure)
    for component_number in range(1, num_components+1):
        mask = (output == component_number)
        masks.append(mask)

    return masks


def score_shape(shape, pixels_needing_explanation, trajectory,
                max_uniq_locs_to_count=100):
    """
    Heuristics. A connected component is good if:
    -It appears in a lot of images
    -It is larger
    -It moves more
    -TODO others

    Parameters
    ----------
    shape : Shape
    pixels_needing_explanation : [ np.ndarray ]

    Returns
    -------
    score : float
        Higher is better.
    """
    num_images_present = 0
    shape_is_isolated_at_least_once = 0
    unique_locs = set()
    max_locs_in_single_frame = 0
    num_new_loc_timesteps = 0
    # Check if shape is present in each image
    for pne, arr in zip(pixels_needing_explanation, trajectory):
        locs = find_shape_matches(shape, arr, pne)
        num_locs = np.sum(locs)
        if num_locs > 0:
            num_images_present += 1
        max_locs_in_single_frame = max(max_locs_in_single_frame, num_locs)

        # Reward movement
        if Hyperparameters.unique_loc_weight != 0:
            argwhere_locs = np.argwhere(locs)
            if len(argwhere_locs) > max_uniq_locs_to_count:
                argwhere_locs = argwhere_locs[:max_uniq_locs_to_count]
            new_loc_timestep = False
            for l in argwhere_locs:
                tupl = tuple(l)
                if tupl not in unique_locs:
                    new_loc_timestep = True
                unique_locs.add(tupl)
            num_new_loc_timesteps += new_loc_timestep

        # Require that the shape is isolated at least once
        if not shape_is_isolated_at_least_once:
            unexplained_locs = find_shape_matches(
                shape, arr, pne, unexplained_only=True)
            if np.sum(unexplained_locs) > 0:
                shape_is_isolated_at_least_once = True

    if not shape_is_isolated_at_least_once:
        return -np.inf

    # Prefer shapes that are larger
    shape_size_normed = shape.mask.size / trajectory[0][..., 0].size
    # import ipdb; ipdb.set_trace()

    return num_images_present + Hyperparameters.shape_size_weight * shape_size_normed + \
        Hyperparameters.unique_loc_weight * num_new_loc_timesteps
    # return (num_images_present, shape_size_normed)


def ssps_are_compatible(ssp1, ssp2):
    """
    Parameters
    ----------
    ssp1 : SingleShapeParse
    ssp2 : SingleShapeParse
    """
    # Compatible if they exist disjointly and are within small distance
    # when they disappear

    first_ssp = None
    second_ssp = None

    # Case 1: ssp1 before ssp2
    if 0 <= ssp2.start_time - ssp1.end_time < Hyperparameters.max_consec_disappearances:
        first_ssp = ssp1
        second_ssp = ssp2

    # Case 2: ssp2 before ssp1
    if 0 <= ssp1.start_time - ssp2.end_time < Hyperparameters.max_consec_disappearances:
        first_ssp = ssp2
        second_ssp = ssp1

    if first_ssp is None:
        # logging.info("CASE 1:", ssp1.start_time, ssp1.end_time, ssp2.start_time, ssp2.end_time)
        return False

    # Check whether tradeoff is small
    first_ssp_last_pos = first_ssp.trajectory[first_ssp.end_time-1]
    second_ssp_first_pos = second_ssp.trajectory[second_ssp.start_time]

    dist = (((np.subtract(first_ssp_last_pos, second_ssp_first_pos))**2)**0.5).sum()
    max_move_dist = max(get_expected_max_move_distance(first_ssp.trajectory),
                        get_expected_max_move_distance(second_ssp.trajectory))
    # logging.info("ssps:", ssp1.ssp_id, ssp2.ssp_id)
    # logging.info("max_move_dist:", max_move_dist)
    # logging.info("dist:", dist)
    if dist < max_move_dist:
        # logging.info("MERGING")
        return True
    # logging.info("CASE 2:", dist)
    return False


def find_shape_matches(shape, arr, pne, threshold=1e-2, unexplained_only=False, debug=False):
    """
    Parameters
    ----------
    shape : Shape
    arr : np.ndarray
    pne : np.ndarray

    Returns
    -------
    matches : np.ndarray
    """
    # if in_isolation:
    # assert unexplained_only


    # Tom's original block

    where_color = np.ones_like(pne)
    for i in range(3):
        where_color[(arr[..., i] != shape.color[i])] = False

    if unexplained_only:
        arr_to_search = where_color & pne
    else:
        arr_to_search = where_color

    ## End block


    ## Attempt at new block. If you want to go this route, what you need to do is never use arr_to_search, and just do matching first. Once you've done it, you can find a way to AND the result with pne, so that you're still only returning matches that needed to be explained.
    ## Or, better, you can still do things in the order that Tom did them, which is presumably more efficient, as the match will be done on a smaller template


    # rect = np.ones((shape.height, shape.width), dtype=bool)
    # res = cv2.matchTemplate(arr_to_search.astype(np.uint8), rect.astype(np.uint8),
        # cv2.TM_SQDIFF, mask=shape.mask.astype(np.uint8))

    # res = cv2.matchTemplate(arr_to_search.astype(np.uint8), shape.mask.astype(np.uint8),
        # cv2.TM_SQDIFF)

    ### PEDRO's new block

    ## This works!! function should return out_res == np.max(out_res)
    res = cv2.matchTemplate(arr_to_search.astype(np.uint8), shape.mask.astype(np.uint8),
                            cv2.TM_CCOEFF_NORMED)

    out_res = np.zeros(arr_to_search.shape, dtype=np.float32)
    out_res[:res.shape[0], :res.shape[1]] = res


    # if np.max(out_res)<.05:
    #     embed()


    ## new block: attempts to match color templates -- should be run without any color reconciliation or rounding. Bug with this is the matching just doesn't work -- it finds the alien template where the base is.
    # new_res = cv2.matchTemplate(arr, shape.full_mask,
    #                                   cv2.TM_CCOEFF_NORMED)

    # new_out_res = np.zeros(arr_to_search.shape, dtype=np.float32)
    # new_out_res[:new_res.shape[0], :new_res.shape[1]] = new_res

    # cross_threshold = new_out_res > threshold
    # best_options = new_out_res == np.max(new_out_res)
    # new_output = np.logical_and(cross_threshold, best_options, pne)
    # cv2.imwrite('tmp/cross_threshold.png',  255 *
    #             cross_threshold.astype(np.uint8))
    # cv2.imwrite('tmp/best_options.png',  255*best_options.astype(np.uint8))
    # cv2.imwrite('tmp/new_output.png',  255*new_output.astype(np.uint8))


    ### end block

    # cv2.imwrite('tmp/arr_to_search.png',  arr_to_search.astype(np.uint8))
    # cv2.imwrite('tmp/res_0.png',  out_res)

    ## If you want to experiment with the different template-matching methods
    # methods = ['cv2.TM_CCOEFF', 'cv2.TM_CCOEFF_NORMED', 'cv2.TM_CCORR',
    #            'cv2.TM_CCORR_NORMED', 'cv2.TM_SQDIFF', 'cv2.TM_SQDIFF_NORMED']
    # for method in methods:
    #     new_res = cv2.matchTemplate(arr, shape.full_mask,
    #                                 eval(method))
    #     cross_threshold = new_out_res > threshold
    #     cv2.imwrite('tmp/cross_threshold_{}.png'.format(method),  255 *
    #                 cross_threshold.astype(np.uint8))


    # embed()

    # template = shape.mask.astype(np.float32)

    # if in_isolation:
    #     padded_template = np.zeros((template.shape[0] + 2, template.shape[1] + 2), dtype=np.float32)
    #     padded_template[0] = -1
    #     padded_template[-1] = -1
    #     padded_template[:, 0] = -1
    #     padded_template[:, -1] = -1
    #     padded_template[1:-1, 1:-1] = template
    #     template = padded_template

    #     padded_arr_to_search = np.zeros((arr_to_search.shape[0] + 2, arr_to_search.shape[1] + 2), dtype=np.float32)
    #     padded_arr_to_search[0] = -1
    #     padded_arr_to_search[-1] = -1
    #     padded_arr_to_search[:, 0] = -1
    #     padded_arr_to_search[:, -1] = -1
    #     padded_arr_to_search[1:-1, 1:-1] = arr_to_search
    #     arr_to_search = padded_arr_to_search


    ### Tom's block
    # conv_res = correlate(arr_to_search.astype(
    #     np.float32), template, mode='valid')
    # cropped_res = 1. - conv_res / np.sum(shape.mask)

    # res = np.ones(arr_to_search.shape, dtype=np.float32)
    # res[:cropped_res.shape[0], :cropped_res.shape[1]] = cropped_res

    # if in_isolation:
        # res = res[1:-1, 1:-1]

    # if debug:
    # imageio.imsave('tmp/debug_arr.png', arr)
    # imageio.imsave('tmp/debug_where_color.png', 255 *
    #                 where_color.astype(np.uint8))
    # imageio.imsave('tmp/debug_arr_to_search.png', 255 *
    #                 arr_to_search.astype(np.uint8))
    # imageio.imsave('tmp/debug_actual_template.png',
    #                 255*shape.mask.astype(np.uint8))
    # imageio.imsave('tmp/debug_rawres.png',
    #                 np.uint8(255*(res + 1 / (res.max() + 1))))
    # imageio.imsave('tmp/debug_res.png', 255*(res < threshold).astype(np.uint8))
    # shape.visualize('tmp/debug_shape.png')
    # logging.info(np.min(res), np.max(res))
        # import ipdb
        # ipdb.set_trace()
    # embed()
    cross_threshold = out_res > threshold
    best_options = out_res == np.max(out_res)
    normal_out = np.logical_and(cross_threshold, best_options)
    cv2.imwrite('tmp/find_shape_cross_threshold.png',  255 *
                cross_threshold.astype(np.uint8))
    cv2.imwrite('tmp/find_shape_best_options.png',  255*best_options.astype(np.uint8))
    cv2.imwrite('tmp/find_shape_normal_out.png',  255*normal_out.astype(np.uint8))

    # if shape.name == 'Screen Shot 2020-03-30 at 1.22.10 PM.png':
        # embed()
    # cv2.imwrite('tmp/new_output.png',  255*new_output.astype(np.uint8))
    # embed()
    # return new_output
    return normal_out
    # return out_res == np.max(out_res)
    # return res < threshold


def get_unique_colors(trajectory):
    """
    Parameters
    ----------
    trajectory : [ np.ndarray ]

    Returns
    -------
    colors : [ (float, float, float) ]
    """
    # from https://github.com/scikit-image/scikit-image/blob/64103e6c90917fcfdef8343fd7dd4df32c910446/skimage/util/unique.py#L47

    # the view in the next line only works if the array is C-contiguous
    ar = np.reshape(trajectory, (-1, 3))
    ar = np.ascontiguousarray(ar)
    # np.unique() finds identical items in a raveled array. To make it
    # see each row as a single item, we create a view of each row as a
    # byte string of length itemsize times number of columns in `ar`
    ar_row_view = ar.view('|S%d' % (ar.itemsize * ar.shape[1]))
    _, unique_row_indices = np.unique(ar_row_view, return_index=True)
    unique_rows = ar[unique_row_indices]
    colors = set([tuple(c) for c in unique_rows])
    return sorted(colors)


def infer_background(trajectory):
    """
    Parameters
    ----------
    trajectory : [ np.ndarray ]

    Returns
    -------
    bg : np.ndarray
    """
    # Find the most common color in the first frame
    a = trajectory[0]
    a2D = a.reshape(-1, a.shape[-1])
    col_range = (256, 256, 256)  # generically : a2D.max(0)+1
    a1D = np.ravel_multi_index(a2D.T, col_range)
    most_common_color = np.unravel_index(np.bincount(a1D).argmax(), col_range)
    bg = np.zeros_like(a)
    bg[..., 0] = most_common_color[0]
    bg[..., 1] = most_common_color[1]
    bg[..., 2] = most_common_color[2]
    return bg


def isolate_color_in_trajectory(trajectory, color):
    """
    Parameters
    ----------
    trajectory : [ np.ndarray ]
    color : (float, float, float)

    Returns
    -------
    pixels_needing_explanation : [ np.ndarray ]
    """
    pixels_needing_explanation = []
    for arr in trajectory:
        assert len(arr.shape) == 3 and arr.shape[2] == len(color)
        pne = np.ones(arr.shape[:2], dtype=bool)
        for channel in range(arr.shape[2]):
            antimask = (arr[..., channel] != color[channel])
            pne[antimask] = False
        pixels_needing_explanation.append(pne)
    return pixels_needing_explanation


def mask_to_bounding_box(mask):
    """
    Parameters
    ----------
    mask : np.ndarray

    Returns
    -------
    bounding_box : ((int, int), (int, int))
    """
    idxs = np.argwhere(mask)
    min_r = np.min(idxs[:, 0])
    min_c = np.min(idxs[:, 1])
    max_r = np.max(idxs[:, 0]) + 1
    max_c = np.max(idxs[:, 1]) + 1
    return ((min_r, min_c), (max_r, max_c))
