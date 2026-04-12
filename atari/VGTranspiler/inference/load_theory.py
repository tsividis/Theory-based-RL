"""Methods to load a state action history and a theory.
"""

from IPython import embed

from absl import app
from absl import flags
from absl import logging

from theory import Theory
# from action_translator import translate_action # BUG: this translator  is wrong.
from collections import defaultdict

import pickle
import hashlib

FLAGS = flags.FLAGS

if __name__ == "__main__":
    flags.DEFINE_string("replay", None, "Path to replay file.", short_name="r")


def generate_class_name(color):
    """Generate a random class name.
    """

    return hashlib.sha1(str(color)).hexdigest()[:8]


def load_theory(state_action_history, base_theory_filename):
    base_theory = Theory(base_desc_filename=FLAGS.base_theory)
    color2class = color2classes(base_theory.game_desc["descriptions"]["classes"])

    for state, _ in state_action_history:
        update_state_names(state, color2class)

    return base_theory, state_action_history


def load_theory_blank(state_action_history, solid_classes=[]):
    """
    TODO(JP): I think that class description should eventually come from perception's
        class manager.
    """
    theory = Theory(base_desc_filename="examples/blank/blank.vgdl")

    # Translate actions.
    sah = []
    for state, action in state_action_history:
        if isinstance(action, list):
            action = action[0]

        sah.append((state, action))
    state_action_history = sah

    # Scrub through the SAH, and generate classes.
    representatives = {}  # Maps class_name to an example instance.
    for state, _ in state_action_history:
        for instance_id, instance in state["instances"].items():
            # rgb = float2rgb(instance["color"])
            # class_name = generate_class_name(rgb)
            class_name = instance["class_name"]
            instance["name"] = class_name

            if not class_name in representatives.keys():
                representatives[class_name] = instance


    # Generate class descriptions
    classes = theory.game_desc["descriptions"]["classes"]

    for class_name, representative in representatives.items():
        shape_name = "rect"

        if shape_name == "rect" or shape_name == "square":
            rect = representative["bounding_rect"]

            width = rect[1][0] - rect[0][0]
            height = rect[0][1] - rect[1][1]

            # width, height = 4*width, 4*height

            shape = {"name": "Rect", "params": [width, height]}
        elif shape_name == "circle":
            diameter = rect[1][0] - rect[0][0]

            shape = {"name": "Circle", "params": [diameter / 2.0]}
        else:
            raise Exception("shape_name %s not implemented" % (shape_name))

        # logging.info(class_name, shape)

        color = tuple([r/255. for r in representative['color']])

        if class_name in ["-1", "-2", "-3", "-4"]:
            elasticity = 0
            mask = 0
        elif class_name in solid_classes:
            elasticity = 1
            mask = 15
        else:
            elasticity = 0
            mask = 0

        class_obj = {
            "name": class_name,
            "children": [],
            "props": {
                "body": {"params": [], "name": "Dynamic"},
                "shape": shape,
                "sprite": shape,
                "color": color,#"BLUE",
                "mass": 1,
                "elasticity": 1 if class_name in solid_classes else 0,
                "mask": 15 if class_name in solid_classes else 0
            },
        }

        classes.append(class_obj)

        # logging
        logging.debug('class_name: {}, mask: {}'.format(
            class_obj["name"],
            class_obj["props"]["mask"]
            )
        )

    first_state, _ = state_action_history[0]
    theory.scene.set_state(first_state, planner_state=False, create_mode=True)

    return theory, state_action_history

def update_missing_classes_in_theory(theory, state, solid_classes=[]):
    """Update theory.
    """
    if theory == None:
        return None

    representatives = {}  # Maps class_name to an example instance.
    for instance_id, instance in state["instances"].items():
        class_name = instance["class_name"]
        instance["name"] = class_name

        if not class_name in representatives.keys():
            representatives[class_name] = instance

    # check if all classes exist in theory
    classes = theory.game_desc["descriptions"]["classes"]
    existing_classes = [c["name"] for c in classes]

    for class_name, representative in representatives.items():
        if class_name in existing_classes:
            continue
        class_description = create_class_description(class_name, representative, solid_classes)
        classes.append(class_description)
        theory._scene = None

    return theory


def create_class_description(class_name, representative, solid_classes):
    """Create a new class description dict.
    """
    shape_name = "rect"

    if shape_name == "rect" or shape_name == "square":
        rect = representative["bounding_rect"]

        width = rect[1][0] - rect[0][0]
        height = rect[0][1] - rect[1][1]

        shape = {"name": "Rect", "params": [width, height]}
    elif shape_name == "circle":
        diameter = rect[1][0] - rect[0][0]

        shape = {"name": "Circle", "params": [diameter / 2.0]}
    else:
        raise Exception("shape_name %s not implemented" % (shape_name))

    color = tuple([r/255. for r in representative['color']])

    class_description = {
        "name": class_name,
        "children": [],
        "props": {
            "body": {"params": [], "name": "Dynamic"},
            "shape": shape,
            "sprite": shape,
            "color": color,#"BLUE",
            "mass": 1, # 500,
            "elasticity": 1 if class_name in solid_classes else 0,
            "mask": 15 if class_name in solid_classes else 0
        },
    }
    return class_description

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

def main(argv):
    # Load state action history.
    with open(FLAGS.replay, "rb") as f:
        state_action_history = pickle.load(f)
    load_theory_blank(state_action_history)


if __name__ == "__main__":
    app.run(main)
