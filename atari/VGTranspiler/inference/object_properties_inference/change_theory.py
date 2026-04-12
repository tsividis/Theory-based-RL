# standard library
import hashlib
from pprint import pprint

# Local
from inference.controller_search_structures import (
    Action,
    ActionSet,
    Mapping,
    PressType,
    Constant,
)


def add_shooting_action_to_agent_action_set(theory, object_classes):
    """Add shooting action to agent action set"""

    # Get theory
    working_theory = theory

    # Exit if we don't have an agent class or bullet class
    # We need both concepts to add shooting action to agent's action set
    if "agent_class" not in object_classes or "bullet_class" not in object_classes:
        return working_theory

    # Get agent class
    agent_class = object_classes["agent_class"]

    # Get the action set for the agent
    node = dfs(working_theory, agent_class)

    # Handle edge case
    if "actionset" not in node["props"].keys():
        return working_theory

    # Get the action set from theory
    agent_action_set_dict = node["props"]["actionset"]

    # Get the action set for the agent
    agent_action_set = get_action_set(working_theory, agent_action_set_dict["name"])

    # Add the shooting action.
    shooting_mapping = build_shooting_mapping(object_classes)

    # create new action set with name
    new_agent_action_set = add_mapping_to_action_set(agent_action_set, shooting_mapping, node)

    # Add modified action set to theory
    set_action_set(working_theory, new_agent_action_set["name"], new_agent_action_set)

    return working_theory

def build_shooting_mapping(object_classes):
    """Build a shooting mapping

    Should I check if the action set allows for shooting? if not change it to one that does?
    """
    # Set SPACE shoot actions (ONLY FOR BULLET CLASS)


    class_name, displacement_from_agent, direction = object_classes["bullet_class"]

    # Build action params
    action_params = [
        Constant(class_name),
        Constant(direction),
        Constant(displacement_from_agent)
    ]

    shooting_mapping =  Mapping(
        "SPACE",
        Action(
            "PlaceObjectNoOrientationWithDirection",
            params=action_params
        ),
        press_type=PressType.START
    )

    return shooting_mapping

def get_action_set(theory, action_set_name):
    """Get the action set from the theory"""
    for action_set in theory.game_desc["descriptions"]["action_sets"]:
        if action_set["name"] == action_set_name:
            return action_set
    return None

def add_mapping_to_action_set(action_set, shooting_mapping, node):
    """Add a mapping to an action set"""

    # check if exact same mapping already exists. If it does then substitute it.
    key = shooting_mapping.inputs[0]
    press_type = shooting_mapping.press_type

    for mapping in action_set["mappings"]:
        if mapping["inputs"][0] == key and mapping["press_type"] == press_type:
            action_set["mappings"].remove(mapping)

    # add shooting mapping to action set
    action_set["mappings"]+=  [m for m in shooting_mapping.serialize(node)]
    return action_set

def add_action_set(theory, class_name, action_set):
    """Add an action set to the theory"""

    # create ActionSet
    action_set = ActionSet(action_set["mappings"])
    name = str(hashlib.sha1(str(class_name)).hexdigest())

    # Remove action sets with the same name from theory.
    for action_set in theory.game_desc["descriptions"]["action_sets"]:
        if action_set["name"] == name:
            theory.game_desc["descriptions"]["action_sets"].remove(action_set)

    # set action set to class
    node = dfs(theory, class_name)
    node["props"]["actionset"] = {"name": name, "params": []}

    # Add action set in theory
    for action_set_attempt in action_set.serialize(name, node):
        set_action_set(theory, name, action_set_attempt)

def set_action_set(theory, name, value):
    for action_set in theory.game_desc["descriptions"]["action_sets"]:
        if action_set["name"] == name:
            action_set["mappings"] = value["mappings"]
            return

    theory.game_desc["descriptions"]["action_sets"].append(value)


def dfs(theory, class_name):
    def helper(nodes):
        for node in nodes:
            if node["name"] == class_name:
                return node

            if "children" in node and len(node["children"]):
                rv = helper(node["children"])
                if rv:
                    return rv

    return helper(theory.game_desc["descriptions"]["classes"])