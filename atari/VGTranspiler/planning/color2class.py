"""
color2class
------------------------------------
Theses functions determines an object's class from its color. Varies according
to VGDL game description.

"""

from vgtranspiler.lexicon.vgdl.vgdl_property import Color

def float2rgb(tup):
    return (int(round(tup[0]*255)),int(round(tup[1]*255)),int(round(tup[2]*255)))

def update_state_names(state, color2class):
    for i_state in state['instances'].values():
        i_state['name'] = color2class[float2rgb(i_state['color'])]

def color2classes(h_classes, color2class={}):
    for vgdl_class in h_classes:
        if 'color' not in vgdl_class['props']:
            color2classes(vgdl_class['children'], color2class)
        else:
            color = vgdl_class['props']['color']
            name = vgdl_class['name']
            if color in Color:
                color = Color[color]
            color2class[color] = name
    return color2class