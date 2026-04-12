from PIL import Image, ImageFont, ImageDraw, ImageEnhance
from hyperparameters import Hyperparameters
from image_tools import scale_image

from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def img_to_bbs(img, entity_id_start=0):
    """
    Parameters
    ----------
    img : np.ndarray

    Returns
    -------
    bbs : dict
        Entity id : { 'dims' : ((min_r, min_c), (max_r, max_c)), 'mask' : np.ndarray }
    """
    assert len(img.shape) == 2
    bbs = {}
    for entity_id, color in enumerate(np.unique(img)):
        entity_rcs = np.argwhere(img == color)
        min_r = np.min(entity_rcs[:, 0])
        min_c = np.min(entity_rcs[:, 1])
        max_r = np.max(entity_rcs[:, 0]) + 1
        max_c = np.max(entity_rcs[:, 1]) + 1
        dims = ((min_r, min_c), (max_r, max_c))
        mask = (img[min_r:max_r, min_c:max_c] == color)
        bbs[entity_id + entity_id_start] = { 
            'dims' : dims,
            'mask' : mask, 
        }
    return bbs

def image_traj_to_bb_traj(imgs, _original_trajectory):
    """
    Parameters
    ----------
    imgs : [ np.ndarray ]

    Returns
    -------
    bbs : [ dict ]
    """
    bb_traj = []
    entity_id_start = 0
    for img in imgs:
        bbs = img_to_bbs(img, entity_id_start=entity_id_start)
        entity_id_start = max(bbs.keys()) + 1
        bb_traj.append(bbs)
    return bb_traj

def merge_bbs(bbs):
    """
    Parameters
    ----------
    bbs : [dict]

    Returns
    -------
    bb : dict
    """
    # Merge dimensions
    minr = minc = np.inf
    maxr = maxc = -np.inf
    for bb in bbs:
        ((mnr, mnc), (mxr, mxc)) = bb['dims']
        minr = min(mnr, minr)
        minc = min(mnc, minc)
        maxr = max(mxr, maxr)
        maxc = max(mxc, maxc)
    new_dims = ((minr, minc), (maxr, maxc))

    # Merge masks
    new_mask = np.zeros(np.subtract(new_dims[1], new_dims[0]), dtype=bool)
    for bb in bbs:

        # Get the offset of this bb from the new one
        (mnr, mnc) = bb['dims'][0]
        bb_offset = (mnr - minr, mnc - minc)
        bb_height, bb_width = np.subtract(bb['dims'][1], bb['dims'][0])
        new_mask[bb_offset[0]:(bb_offset[0]+bb_height),
                 bb_offset[1]:(bb_offset[1]+bb_width)] = bb['mask']

    return {'dims' : new_dims, 'mask' : new_mask}

def entity_trajectories_to_bb_trajectory(entity_to_trajectory):
    """
    Parameters
    ----------
    entity_to_trajectory : { int : [ dict ] }

    Returns
    -------
    bb_trajectory : [ { int : dict} ]
    """
    bb_trajectory_dict = {}

    for eid, entity_trajectory in entity_to_trajectory.items():
        for t, bb in enumerate(entity_trajectory):
            if bb is None:
                continue
            if t not in bb_trajectory_dict:
                bb_trajectory_dict[t] = {}
            bb_trajectory_dict[t][eid] = bb

    bb_trajectory = []
    for t in sorted(bb_trajectory_dict):
        bb_trajectory.append(bb_trajectory_dict[t])
    return bb_trajectory

def match_bbs_by_color_and_prox(bb_traj, original_trajectory):
    """
    Parameters
    ----------
    bb_traj : [ dict ]

    Returns
    -------
    new_bb_traj : [ dict ]
    """
    # Build a graph
    graph = nx.Graph()

    # Nodes are (entity_id, time_step)
    graph_drawing_pos = {}
    for time_step, bbs in enumerate(bb_traj):
        nodes = [(eid, time_step) for eid in sorted(bbs)]
        graph.add_nodes_from(nodes)

        for i, node in enumerate(nodes):
            graph_drawing_pos[node] = (time_step, i)

    # Add edges if pair is close enough
    for t0, bbs0 in enumerate(bb_traj[:-1]):
        img0 = original_trajectory[t0]
        t1 = t0 + 1
        bbs1 = bb_traj[t1]
        img1 = original_trajectory[t1]
        for eid0, bb0 in bbs0.items():
            for eid1, bb1 in bbs1.items():
                if color_and_prox_close_enough(bb0, bb1, img0, img1):
                    graph.add_edge((eid0, t0), (eid1, t1))

    # Visualize the graph (for debugging)
    # nx.draw(graph, graph_drawing_pos, node_size=10)
    # plt.show()
    # import pdb; pdb.set_trace()

    # Find connected components, create new entities
    entity_to_trajectory = {}
    for new_eid, cc in enumerate(nx.connected_components(graph)):

        # Time step -> bbs
        entity_bbs_over_time = defaultdict(list)
        for (eid, t) in cc:
            bb = bb_traj[t][eid]
            entity_bbs_over_time[t].append(bb)

        # Time step -> bb or None
        entity_trajectory = []
        for t in range(len(bb_traj)):
            if t in entity_bbs_over_time:
                bb = merge_bbs(entity_bbs_over_time[t])
            else:
                bb = None
            entity_trajectory.append(bb)

        entity_to_trajectory[new_eid] = entity_trajectory

    # Recover bb trajectory
    return entity_trajectories_to_bb_trajectory(entity_to_trajectory)

def get_distance_between_bbs(bb0, bb1):
    """
    Parameters
    ----------
    bb0 : dict
    bb1 : dict

    Returns
    -------
    dist : float
    """
    return rect_distance(bb0['dims'], bb1['dims'])

def dist(x, y):
    return np.sqrt(np.sum((np.subtract(x, y))**2))

def rect_distance(rect1, rect2):
    # https://stackoverflow.com/questions/4978323/how-to-calculate-distance-between-two-rectangles-context-a-game-in-lua
    (x1, y1), (x1b, y1b) = rect1
    (x2, y2), (x2b, y2b) = rect2
    left = x2b < x1
    right = x1b < x2
    bottom = y2b < y1
    top = y1b < y2
    if top and left:
        return dist((x1, y1b), (x2b, y2))
    elif left and bottom:
        return dist((x1, y1), (x2b, y2b))
    elif bottom and right:
        return dist((x1b, y1), (x2, y2b))
    elif right and top:
        return dist((x1b, y1b), (x2, y2))
    elif left:
        return x1 - x2b
    elif right:
        return x2 - x1b
    elif bottom:
        return y1 - y2b
    elif top:
        return y2 - y1b
    else:             # rectangles intersect
        return 0.

def get_bb_average_color(bb, img):
    """
    Parameters
    ----------
    bb : dict
    img : np.ndarray

    Returns
    -------
    average_color : float or (float, float, floate)
    """
    (minr, minc), (maxr, maxc) = bb['dims']
    subimg = img[minr:maxr, minc:maxc]
    return subimg[bb['mask']].mean()

def color_and_prox_close_enough(bb0, bb1, img0, img1):
    """
    Parameters
    ----------
    bb0 : dict
    bb1 : dict

    Returns
    -------
    close_enough : bool
    """
    avg_color0 = get_bb_average_color(bb0, img0)
    avg_color1 = get_bb_average_color(bb1, img1)

    if not np.allclose(avg_color0, avg_color1):
        return False

    dist = get_distance_between_bbs(bb0, bb1)
    return dist < Hyperparameters.epsilon


def scale_bbs(bbs, sf):
    """
    Parameters
    ----------
    bbs : dict
    scale_factor : int

    Returns
    -------
    bbs : dict
    """
    new_bbs = {}
    for entity_id, bb in bbs.items():
        ((mnr, mnc), (mxr, mxc)) = bb['dims']
        scaled_dims = ((sf*mnr, sf*mnc), (sf*mxr, sf*mxc))
        scaled_mask = scale_image(bb['mask'], sf) 
        new_bbs[entity_id] = {'dims' : scaled_dims, 'mask' : scaled_mask}
    return new_bbs

def visualize_bbs(bbs, img, scale_factor=1):
    """
    Parameters
    ----------
    bbs : dict
    img : np.ndarray

    Returns
    -------
    img : np.ndarray
        With bounding boxes drawn on top of original.
    """
    if len(img.shape) != 3:
        import ipdb; ipdb.set_trace()
        raise Exception("Can only visualize bbs for RGB images")

    if scale_factor != 1:
        img = scale_image(img, scale_factor)
        bbs = scale_bbs(bbs, scale_factor)

    img = Image.fromarray(img, "RGB").convert("RGBA")
    for entity_id in sorted(bbs):
        overlay = Image.new('RGBA', img.size, (0,0,0,0))
        draw = ImageDraw.Draw(overlay)

        (min_r, min_c), (max_r, max_c) = bbs[entity_id]['dims']
        dims = ((min_c, min_r), (max_c, max_r))
        draw.rectangle(dims, fill=(0,0,0,0), outline='white', width=2)
    
        try:
            font = ImageFont.truetype("/System/Library/Fonts/keyboard.ttf", 12)
        except OSError:
            font = None
        draw.text((dims[0][0]+2, dims[0][1]+2), "{}".format(entity_id), fill='white', font=font)

        img = Image.alpha_composite(img, overlay)

    img = img.convert("RGB")
    return np.asarray(img)