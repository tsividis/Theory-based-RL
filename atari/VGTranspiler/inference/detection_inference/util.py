from IPython import embed
from vgtranspiler.lexicon.vgdl.vgdl_property import Color, rgb2Color
import webcolors

def filter_state(current_state):
    '''
    Current state is {id: obj} mapping of the SAH for a given timestep.
    '''
    return {id: obj for id, obj in current_state.items() if 'interpolated' != obj['existence_flag']}

def color2rgb(requested_colour):
    if all([c<=1. for c in requested_colour]):
        ## likely playing a vgdl game; convert to rgb
        requested_colour = tuple([round(c*255) for c in requested_colour])
    return requested_colour


def closest_color(requested_colour):

    if all([c<=1. for c in requested_colour]):
        ## likely playing a vgdl game; convert to rgb
        requested_colour = tuple([int(round(c*255)) for c in requested_colour])

    if requested_colour in rgb2Color:
        return rgb2Color[requested_colour]

    min_colours = {}
    for key, name in webcolors.css3_hex_to_names.items():
        r_c, g_c, b_c = webcolors.hex_to_rgb(key)
        rd = (r_c - requested_colour[0]) ** 2
        gd = (g_c - requested_colour[1]) ** 2
        bd = (b_c - requested_colour[2]) ** 2
        min_colours[(rd + gd + bd)] = name
    return str(min_colours[min(min_colours.keys())])


def color_to_name(color):
    '''
    Identical to function in effect detectors, given the 3-number tuple of RGB values, we
    grab the object color and return the object name.
    '''
    # from vgtranspiler.lexicon.vgdl.vgdl_property import Color
    #
    # inverse_colors = {(v[0] / 255., v[1] / 255., v[2] / 255.): k for k, v in Color.items()}
    # if color in inverse_colors:
    #     return inverse_colors[color] + '_object'
    # else:
    #     return str(color) + '_object'
    
    ## should normally be this (2/27/20)
    return closest_color(color) #+ '_object'
    # if all([c<=1. for c in color]):
    #     ## likely playing a vgdl game; convert to rgb
    #     requested_colour = tuple([round(c*255) for c in color])
    #     return requested_colour


def distance(l1, l2):
    '''
    Helper function: given two position tuples (l1 and l2), returns cartesian distance between them.
    '''
    return math.sqrt((l1[0] - l2[0])**2 + (l1[1] - l2[1])**2)


class ObjectClass:
    ## Main object representation -- this is the bottleneck for what features of perception-detected objects constitute a unique class

    def __init__(self, detected_object):
        ## Class identity is determined upstream
        self.class_name = detected_object['class_name']
        self.id = detected_object['id']

    def __repr__(self):
        return "(class: {}, id: {})".format(self.class_name, self.id)

    def __hash__(self):
        return hash(tuple([self.class_name, self.id]))

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __lt__(self, other):
        return (self.class_name, self.id) < (other.class_name, other.id)

# class ObjectClass:
#     ## Main object representation -- this is the bottleneck for what features of perception-detected objects constitute a unique class

#     def __init__(self, detected_object):
#         ## Assumptions of what determines class identity -- can be changed
#         ## NOTE: if you change these, change the __repr__ and __lt__ definitions.
#         self.object_identity_features = ['color', 'bounding_rect_dimensions', 'id']

#         for key in self.object_identity_features:
#             setattr(self, key, detected_object[key])

#         if 'color' in self.object_identity_features:
#             self.color = color_to_name(detected_object['color'])
#         if 'bounding_rect_dimensions' in self.object_identity_features:
#             self.bounding_rect_dimensions = tuple([round(d,3) for d in self.bounding_rect_dimensions])
        
#         if 'id' in self.object_identity_features:
#             self.name = str(self.id)

#     def __repr__(self):
#         if hasattr(self, 'name'):
#             return self.name
#         elif 'color' in self.object_identity_features and 'bounding_rect_dimensions' in self.object_identity_features:
#             return str((self.color, self.bounding_rect_dimensions))
#         else:
#             print "You've changed the features that determine class identity; need to edit ObjectClass __repr__"
#             embed()

#     def __hash__(self):
#         return hash(tuple([self.__dict__[k] for k in sorted(self.__dict__.keys()) if k!='object_identity_features']))

#     def __eq__(self, other):
#         return hash(self)==hash(other)

#     def __lt__(self, other):
#         if 'color' in self.object_identity_features and 'bounding_rect_dimensions' in self.object_identity_features:
#             return (self.color, self.bounding_rect_dimensions) < (other.color, other.bounding_rect_dimensions)
#         else:
#             print "You've changed the features that determine class identity; need to edit ObjectClass __lt__"
#             embed()
