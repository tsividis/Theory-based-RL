# Standard library
import copy

# Third Party
import numpy as np

# Local
from perception.conncomp.object import GENERIC_OBJECT


def add_features_from_bounding_rectangle(obj, bounding_rectangle):
    """Adds the object features that can be calculated from a bounding rectangle to the
    object (bounding_box, position, sprite_hash and dimensions)

    Parameters
    ----------
    obj : dict
        Dictionary with an object
    bounding_rectangle : list
        list containing the bounding rectangle ([[x1,y1],[x2,y2]])
    """
    x0, y0 = bounding_rectangle[0]
    x1, y1 = bounding_rectangle[1]
    w = abs(x1 - x0)
    h = abs(y1 - y0)
    obj["bounding_rect"] = bounding_rectangle
    obj["bounding_box"] = (x0, y0, w, h)
    obj["position"] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    obj["sprite_hash"] = (h, w)
    obj["bounding_rect_dimensions"] = (w, h)


def build_EOS_objects(screen_width, screen_height):
    """Add EOS object to timestep."""
    bounding_rectangles = [
        ((0, screen_height + 10), (screen_width, screen_height)),  # TOP EOS: class -1
        ((0, 0), (screen_width, -10)),  # Bottom EOS  class -2
        ((-10, screen_height), (0, 0)),  # Left EOS  class -3
        ((screen_width, screen_height), (screen_width + 10, 0)),  # Right EOS  class -4
    ]

    eos_objects = []
    for eos_number in range(1, 5):
        bounding_rectangle = bounding_rectangles[eos_number - 1]
        eos_object = copy.deepcopy(GENERIC_OBJECT)
        eos_object["id"] = -(eos_number + 1000)
        eos_object["class_name"] = str(-eos_number)
        eos_object["name"] = str(-eos_number)
        add_features_from_bounding_rectangle(eos_object, bounding_rectangle)
        eos_objects.append(eos_object)

    return eos_objects


def build_zoc_object(bounding_rectangle):
    """Creates the Zone Of Control object given it's bounding rectangle.

    Parameters
    ----------
    bounding_rectangle : list
        list containing the bounding rectangle ([[x1,y1],[x2,y2]])
    """
    zoc_object = copy.deepcopy(GENERIC_OBJECT)

    zoc_object["id"] = -2001
    zoc_object["class_name"] = "-2001"
    zoc_object["name"] = "-2001"
    add_features_from_bounding_rectangle(zoc_object, bounding_rectangle)

    return zoc_object

def build_freeway_objects():
    """Creates the Freeway invisible object.
    """
    SCREEN_WIDTH = 160
    bounding_rectangle = ((0, 210), (SCREEN_WIDTH, 197))
    class_name = "-888"
    _id = -888

    obj = copy.deepcopy(GENERIC_OBJECT)

    obj["id"] = _id
    obj["class_name"] = str(class_name)
    obj["name"] = str(class_name)
    add_features_from_bounding_rectangle(obj, bounding_rectangle)

    return [obj]

def get_si_boundary_object(class_name, bounding_rectange):
    """Creates the SI boundaries object."""
    si_boundaries_object = copy.deepcopy(GENERIC_OBJECT)

    si_boundaries_object["id"] = class_name
    si_boundaries_object["class_name"] = str(class_name)
    si_boundaries_object["name"] = str(class_name)
    add_features_from_bounding_rectangle(si_boundaries_object, bounding_rectange)

    return si_boundaries_object


def build_si_boundaries_objects():
    """Creates the SI boundaries object."""

    left_si_bounding_rect = ((0, 35), (34, 15))
    right_si_bounding_rect = ((126, 35), (160, 15))

    left_si_boundary_obj = get_si_boundary_object(-2002, left_si_bounding_rect)
    right_si_boundary_obj = get_si_boundary_object(-2003, right_si_bounding_rect)

    return [left_si_boundary_obj, right_si_boundary_obj]
