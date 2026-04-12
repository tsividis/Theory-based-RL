from absl import logging


def get_solid_classes(
    detected_conditions, non_perceived_solid_classes, non_perceived_non_solid_classes
):
    """get classes whose instances participate in physics collisions"""
    logging.debug("===========================")
    logging.debug("PHYSICS COLLISIONS DETECTED BEFORE SOLID CLASS DETECTION")
    solid_classes = []
    for t in range(len(detected_conditions)):
        collision_conditions = [
            dc for dc in detected_conditions[t] if "Collision" in str(dc.name)
        ]
        if collision_conditions != []:
            pass
            # HACK(JP): Log the collisions at every step.
            # logging.debug("t={}: {}".format(t, collision_conditions))
        for dc in detected_conditions[t]:
            if dc.name != "PhysicsCollision":
                continue
            class_1 = dc.params[0].class_name
            class_2 = dc.params[1].class_name
            solid_classes.append(str(class_1))
            solid_classes.append(str(class_2))
    logging.debug("============================")
    solid_classes = set(solid_classes) - non_perceived_non_solid_classes
    solid_classes.update(non_perceived_solid_classes)
    return list(solid_classes)


def make_static(theory, class_name):
    logging.info("MAKE STATIC: {}".format(class_name))
    classes = theory.game_desc["descriptions"]["classes"]

    for clazz in classes:
        if clazz["name"] == class_name:
            if "mass" in clazz["props"]:
                del clazz["props"]["mass"]
            clazz["props"]["body"] = {"params": [], "name": "Static"}


def make_non_static(theory, class_name):
    """ """
    logging.info("MAKE NON-STATIC: {}".format(class_name))
    classes = theory.game_desc["descriptions"]["classes"]

    for clazz in classes:
        if clazz["name"] == class_name:
            if "mass" not in clazz["props"].keys():
                clazz["props"]["mass"] = 1
            clazz["props"]["body"] = {"params": [], "name": "Dynamic"}


def did_class_move(class_name, state_action_history):
    """
    We count the number of objects of a certain class that move in the SAH. Then, we
    divide that count between the number of states where an object of the class
    was present.

    I
    """
    # HACK(GENERAL: Hard coding - should be altered if screen size changes?)
    MOVEMENT_THRESHOLD = 0.10
    last_position = {}
    moves = 0
    num_observed_objects = 0
    states_with_object_from_class = False
    count = 0

    for state, action in state_action_history:
        for instance_id, instance_state in state["instances"].iteritems():
            if instance_state["name"] != class_name:
                continue
            num_observed_objects += 1
            states_with_object_from_class = True

            current_position = instance_state["position"]

            if instance_id in last_position.keys():
                if last_position[instance_id] != current_position:
                    moves += 1

            last_position[instance_id] = current_position

        if states_with_object_from_class:
            count += 1
        states_with_object_from_class = False

    if count > 0:
        percent_moved = min(float(moves) / count, 1.0)
    else:
        percent_moved = 0.0

    logging.info("DID CLASS MOVE: {} := {}".format(class_name, percent_moved))

    class_movement = {
        "did_class_move": percent_moved > MOVEMENT_THRESHOLD,
        "class_percentage_moved": percent_moved,
    }

    return class_movement


def choose_classes_to_omit(non_perceived_classes):
    """Choose subset of classes to omit in inference."""
    objects_to_omit = set()
    objects_to_omit.add("999") # Default class for non-parsed objects.
    objects_to_omit.update(non_perceived_classes)
    return objects_to_omit


def get_moving_classes_from_sah(sah, classes, class_movement, non_perceived_classes):
    classes_to_omit = choose_classes_to_omit(non_perceived_classes)
    classes_that_move = set()
    for class_name in classes:
        class_movement[class_name] = did_class_move(class_name, sah)
        if (
            class_name not in classes_to_omit
            and class_movement[class_name]["did_class_move"]
        ):
            classes_that_move.add(class_name)

    return classes_that_move
