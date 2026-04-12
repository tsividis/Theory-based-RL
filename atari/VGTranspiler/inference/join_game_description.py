"""
game_description.py
-----
"""

def join_game_descriptions(old_game_desc, new_game_desc):
    """We want to do a full join of the theories only when we are loading a custom theory.
    """
    join_classes(old_game_desc, new_game_desc)
    join_action_sets(old_game_desc, new_game_desc)
    join_rules(old_game_desc, new_game_desc)



def join_classes(old_game_desc, new_game_desc):
    """We want to update those classes that had a controller change while keeping the classes that
    """
    old_classes = old_game_desc["descriptions"]["classes"]
    new_classes = new_game_desc["descriptions"]["classes"]
    existing_classes = [clazz["name"] for clazz in old_classes]

    # TODO(JP): Need to test.
    for old_class in old_classes:
        class_already_exists = len([tmp for tmp in new_classes if tmp["name"] == old_class["name"]]) > 0
        if not class_already_exists:
            new_classes.append(old_class)

    # for new_class in new_classes:
    #     if new_class["name"] in existing_classes:
    #         old_classes = [tmp for tmp in old_classes if tmp["name"] != new_class["name"]]
    #         old_classes.append(new_class)
    #     if new_class not in old_classes:
    #         old_classes.append(new_class)

    old_game_desc["descriptions"]["classes"] = new_classes


def join_action_sets(old_game_desc, new_game_desc):
    """I suspect that the hash of the action sets will not change but the content of
    the action set might be updated. So we want to update those for which we have a
    different actionset.
    """
    old_action_sets  = old_game_desc["descriptions"]["action_sets"]
    new_action_sets  = new_game_desc["descriptions"]["action_sets"]
    existing_action_sets = [action_set["name"] for action_set in old_action_sets]

    # TODO(JP): Need to test.
    for old_action_set in old_action_sets:
        action_set_already_exists = len([tmp for tmp in new_action_sets if tmp["name"] == old_action_set["name"]]) > 0
        if not action_set_already_exists:
            new_action_sets.append(old_action_set)

    # for new_action_set in new_action_sets:
    #     if new_action_set["name"] in existing_action_sets:
    #         old_action_sets = [tmp for tmp in old_action_sets if tmp["name"] != new_action_set["name"]]
    #         old_action_sets.append(new_action_set)
    #     if new_action_set not in old_action_sets:
    #         old_action_sets.append(new_action_set)

    old_game_desc["descriptions"]["action_sets"] = new_action_sets


def join_rules(old_game_desc, new_game_desc):
    """We only want to do this when we are preloading a theory because we want to keep
    rules around that are not inferred from the sah.
    """
    old_rules  = old_game_desc["descriptions"]["rules"]
    new_rules  = new_game_desc["descriptions"]["rules"]

    for new_rule in new_rules:
        if new_rule not in old_rules:
            old_rules.append(new_rule)
    old_game_desc["descriptions"]["rules"] = old_rules
