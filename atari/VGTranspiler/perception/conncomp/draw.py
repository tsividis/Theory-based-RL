"""
draw.py
----------
Functions to draw informative elements in game frame.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from random import randint

# Third party
from absl import logging
from absl import flags
import cv2
import numpy as np

FLAGS = flags.FLAGS

# BRG
COLORS_TO_BGR = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 187, 50),
    "white": (255, 255, 255),
    "orange": (0, 119, 255)
}

#####################
#                   #
#     Functions     #
#                   #
#####################


def draw_object_labels(img, resize_factor, trajectory_timestep):
    """Draw object id and class id for each object in frame.
    """
    for obj_id in trajectory_timestep["objects"]:
        cv2.putText(
            img,
            str(obj_id) + ":" + str(trajectory_timestep["objects"][obj_id]["class_id"]),
            tuple((resize_factor * trajectory_timestep["objects"][obj_id]["centroid"]).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .07 * resize_factor,
            (255, 255, 255),
            max(int(.2 * resize_factor), 1),
            cv2.LINE_AA,
        )

def draw_text_banner(img, resize_factor, text):
    """Draw big text banner in the top middle part of the screen.

    This function is used for the banners:
        "AGENT FROZE", "WORLD FROZEN", "RANDOM ACTIONS", and "TAKE NONE ACTION".
    """
    cv2.putText(
        img,
        text,
        tuple((50 * resize_factor, 20 * resize_factor)),
        cv2.FONT_HERSHEY_SIMPLEX,
        .3*resize_factor,
        (255, 255, 255),
        max(int(.2 * resize_factor), 1),
        cv2.LINE_AA,
    )

def draw_events_information(LINE, conditions_in_timestep, effects_in_timestep, **kwargs):
    LINE = write("", LINE, **kwargs)
    LINE = write("", LINE, **kwargs)
    LINE = write("CONDITIONS DETECTED ({})".format(len(conditions_in_timestep)), LINE, **kwargs)
    for cond in conditions_in_timestep:
        LINE = write("{}".format(str(cond)), LINE, **kwargs)

    LINE = write("", LINE, **kwargs)
    LINE = write("EFFECTS DETECTED ({})".format(len(effects_in_timestep)), LINE, **kwargs)
    for effect in effects_in_timestep:
        LINE = write("{}".format(str(effect)), LINE, **kwargs)

    return LINE

def draw_logs(img, resize_factor, trajectory_timestep, **kwargs):
    """Draw big text banner in the top middle part of the screen.

    This function is used for the banners:
        "AGENT FROZE", "WORLD FROZEN", "RANDOM ACTIONS", and "TAKE NONE ACTION".
    """
    LINE = 0
    HORIZONTAL_DISPLACEMENT = 1.60
    game_w, game_h = trajectory_timestep['width'], trajectory_timestep['height']
    planner_info = kwargs["planner_info"]
    rules_info = kwargs["rules_info"]
    poi_info = kwargs["poi_info"]
    object_classes = kwargs["object_classes"]
    grapher = kwargs["grapher"]

    if grapher != None:
        LINE = draw_score(
            LINE,
            grapher,
            img=img,
            game_w=game_w,
            game_h=game_h,
            resize_factor=resize_factor,
            horizontal_displacement=HORIZONTAL_DISPLACEMENT,
        )

    LINE = draw_object_concepts(
        LINE,
        object_classes,
        img=img,
        game_w=game_w,
        game_h=game_h,
        resize_factor=resize_factor,
        horizontal_displacement=HORIZONTAL_DISPLACEMENT,
    )

    LINE = draw_rules_information(
        LINE,
        rules_info,
        img=img,
        game_w=game_w,
        game_h=game_h,
        resize_factor=resize_factor,
        horizontal_displacement=HORIZONTAL_DISPLACEMENT,
    )
    # conditions_in_timestep = kwargs["conditions_in_timestep"]
    # effects_in_timestep = kwargs["effects_in_timestep"]
    # LINE = draw_events_information(
    #     LINE,
    #     conditions_in_timestep,
    #     effects_in_timestep,
    #     img=img,
    #     game_w=game_w,
    #     game_h=game_h,
    #     resize_factor=resize_factor,
    #     horizontal_displacement=1.5,
    # )
    LINE = draw_planner_events_information(
        LINE,
        planner_info,
        img=img,
        game_w=game_w,
        game_h=game_h,
        resize_factor=resize_factor,
        horizontal_displacement=HORIZONTAL_DISPLACEMENT,
    )

    LINE = 0

    LINE = draw_planner_information(
        LINE,
        planner_info,
        img=img,
        game_w=game_w,
        game_h=game_h,
        resize_factor=resize_factor,
    )

    draw_poi_information(
        planner_info,
        poi_info,
        img=img,
        game_w=game_w,
        game_h=game_h,
        resize_factor=resize_factor,
    )

    # LINE = draw_rules_information(LINE, planner_info, img=img, game_w=game_w, game_h=game_h, resize_factor=resize_factor)

def draw_poi_information(planner_info, poi_info, **kwargs):
    """Draw relevant information to debug POI.

        1. Actual POI guiding the reward.
        2. Paddle's ZOC.
        3. Ball trajectory.
    """
    img = kwargs["img"]
    resize_factor = kwargs["resize_factor"]
    game_h = kwargs["game_h"]

    def draw_circle(p, color, size=10):
        cord = (int(p[0]*resize_factor), int((game_h-p[1])*resize_factor))
        cv2.circle(img, cord, size, COLORS_TO_BGR[color], -1)

    for key, value in planner_info.iteritems():
        if key == "positions_of_interest":
            for p in value:
                draw_circle(p, "white")

    if "ball_positions" in poi_info.keys():
        # logging.info("DRAW BALL POSITIONS")
        for p in poi_info["ball_positions"]:
            draw_circle(p, "blue", size=5)

    if "zone_of_control" in poi_info.keys():
        # logging.info("ZONE OF CONTROL")
        for p in poi_info["zone_of_control"]:
            draw_circle(p, "orange", size=5)

def draw_planner_events_information(LINE, planner_info, **kwargs):
    """[summary]
    """
    LINE = write("", LINE, **kwargs)
    LINE = write("", LINE, **kwargs)
    if "timestep" in planner_info.keys():
        ts = planner_info["timestep"]

        for key, value in planner_info.iteritems():
            if key in ["plan"]:
                LINE = write("", LINE, **kwargs)
                LINE = write("PLANNER CONDITIONS DETECTED", LINE, **kwargs)
                for step in value:
                    if ts in step["ground_truth_conditions"].keys():
                        conditions = step["ground_truth_conditions"][ts]
                        for condition in conditions:
                            LINE = write("{}".format(str(condition)), LINE, **kwargs)

                LINE = write("", LINE, **kwargs)
                LINE = write("PLANNER EFFECTS DETECTED", LINE, **kwargs)
                for step in value:
                    if ts in step["ground_truth_effects"].keys():
                        effects = step["ground_truth_effects"][ts]
                        for effect in effects:
                            LINE = write("{}".format(str(effect)), LINE, **kwargs)

    return LINE

def draw_planner_information(LINE, planner_info, **kwargs):
    """[summary]
    """
    for key, value in planner_info.iteritems():
        if key in ["timestep", "num_action_taken_from_plan"]:
            LINE = write("{}: {}".format(key, value), LINE, **kwargs)
        elif key == "subgoal_reached_in_plan":
            color = "green" if value else "red"
            LINE = write("{}: {}".format(key, value), LINE, color, **kwargs)

    for key, value in planner_info.iteritems():
        if key in ["plan"]:
            LINE = write("Plan size: {}".format(len(planner_info["plan"])), LINE, **kwargs)
            LINE = write("", LINE, **kwargs)
            LINE = write("-"*35, LINE, **kwargs)

            for step in value:
                ts = step["timestep"]
                LINE = write("{}: {}".format("action", str(step["action"])), LINE, "blue", **kwargs)
                LINE = write("{}: {}".format("hold_action", str(step["hold_action"])), LINE, **kwargs)
                LINE = write("{}: {}".format("value", str(step["value"])), LINE, **kwargs)

                for k, v in step.iteritems():
                    if k == "value_dict":
                        for h, hv in v.iteritems():
                            subgoal_reached = hv[0]
                            heuristic_value = hv[1]
                            subgoals = hv[2]

                            if heuristic_value != 0 or subgoal_reached == True:
                                msg = "    {}: {}, {}".format(str(h), str(subgoal_reached), str(heuristic_value))
                                LINE = write(msg, LINE, **kwargs)
                                for subgoal in subgoals:
                                    msg = "           {}".format(str(subgoal))
                                    LINE = write(msg, LINE, "orange", **kwargs)
                LINE = write("-"*35, LINE, **kwargs)
    return LINE

def draw_score(LINE, grapher, **kwargs):
    LINE = write("SCORE", LINE, **kwargs)
    LINE = write("-"*35, LINE, **kwargs)
    LINE = write(
        "Max score {} achieved at {} timesteps".format(
            grapher["max_score"],
            grapher["max_score_time"]
        ),
        LINE,
        **kwargs
    )
    LINE = write(
        "Total elapsed time {} seconds".format(grapher["total_elapsed_time"]),
        LINE,
        **kwargs
    )
    LINE = write("", LINE, **kwargs)
    LINE = write("", LINE, **kwargs)
    return LINE


def draw_object_concepts(LINE, object_classes, **kwargs):
    LINE = write("OBJECT CONCEPTS", LINE, **kwargs)
    LINE = write("-"*35, LINE, **kwargs)

    for k,v in object_classes.iteritems():
        if k == 'ball_class':
            LINE = write(
                "{}: class_name: {}, walking_direction: {}".format(k, v[0], v[2]),
                LINE,
                **kwargs
            )
            LINE = write(
                "       velocity: ({}, {})".format(v[1][0], v[1][1]),
                LINE,
                **kwargs
            )
        elif k == 'bullet_class':
            LINE = write(
                "{}: class_name: {}, walking_direction: {}".format(k, v[0], v[2]),
                LINE,
                **kwargs
            )
        else:
            LINE = write(
                "{}: class_name: {}".format(k, v),
                LINE,
                **kwargs
            )

    LINE = write("", LINE, **kwargs)
    LINE = write("", LINE, **kwargs)

    return LINE

def draw_rules_information(LINE, rules_info, **kwargs):
    LINE = write("RULES ({})".format(len(rules_info)), LINE, **kwargs)
    for rule, score in rules_info:
        LINE = write("{}: {}".format(score, str(rule)), LINE, **kwargs)
    return LINE

def write(text, LINE, color="white", **kwargs):
    resize_factor = kwargs["resize_factor"]
    horizontal_displacement = kwargs["horizontal_displacement"] if "horizontal_displacement" in kwargs.keys() else 1
    img = kwargs["img"]
    cv2.putText(
        img,
        text,
        tuple(
            (
                20 * resize_factor + int(horizontal_displacement * kwargs["game_w"]) * resize_factor,
                20 * resize_factor + LINE * 3 * resize_factor
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        .07*resize_factor,
        COLORS_TO_BGR[color],
        1,
        cv2.LINE_AA,
    )
    return LINE + 1

def draw_controller_labels(img, resize_factor, trajectory_timestep, game_desc):
    """Draw big text banner in the top middle part of the screen.
    """
    if game_desc == {}:
        return

    for _, obj in trajectory_timestep["objects"].iteritems():
        class_name = obj["class_id"]
        classes = game_desc["descriptions"]["classes"]
        controller_type = "None"
        for c in classes:
            if "name" in c.keys() and c["name"] == class_name:
                if "controller" in c["props"].keys() and "name" in c["props"]["controller"].keys():
                    controller_type = c["props"]["controller"]["name"]

        # compute bar graph coordinates
        _x, _y, w, h = np.array(obj["bounding_box"]) * resize_factor
        x = _x + w + (2 * resize_factor)
        y = _y + h

        cv2.putText(
            img,
            controller_type,
            (x, y + 2 * resize_factor),
            cv2.FONT_HERSHEY_SIMPLEX,
            .06 * resize_factor,
            (255, 255, 255),
            max(int(.1 * resize_factor), 1),
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "aa: {}".format(obj["area_anomaly"]),
            (x, y + 4 * resize_factor),
            cv2.FONT_HERSHEY_SIMPLEX,
            .06 * resize_factor,
            (255, 255, 255),
            max(int(.1 * resize_factor), 1),
            cv2.LINE_AA,
        )

def draw_controller_error_bars(img, resize_factor, trajectory_timestep, controller_error_deltas):
    """Draw big text banner in the top middle part of the screen.
    """
    for _, obj in trajectory_timestep["objects"].iteritems():

        if obj["class_id"] not in controller_error_deltas[0].keys():
            continue

        # error_delta = randint(0,(10*resize_factor))
        error_delta = int(controller_error_deltas[0][obj["class_id"]]["delta"])
        controller = controller_error_deltas[0][obj["class_id"]]["controller"]
        controller_type = controller[0] if controller != "None" else controller

        # compute bar graph coordinates
        _x, _y, w, h = np.array(obj["bounding_box"]) * resize_factor
        x = _x + w + (2 * resize_factor)
        y = _y + h

        draw_error_plot(img, resize_factor, x, y, error_delta, controller_type)

def draw_error_plot(img, resize_factor, x, y, error_delta, controller_type):
    """Plot error graph for object in frame.
    """
    # Draw white bar graph background
    plot_start = (x, y)
    plot_end = (x, y - (10*resize_factor))
    cv2.line(img, plot_start, plot_end, (255,255,255), 3)

    # Draw bar graph
    fill_start_point = (x, y)
    fill_end_point = (x, y - error_delta)
    color = get_bar_color(error_delta, resize_factor)
    cv2.line(img, fill_start_point, fill_end_point, color, 3)

    # Draw error label
    cv2.putText(
        img,
        "e="+ str(error_delta),
        (x + 1 * resize_factor, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        .06 * resize_factor,
        (255, 255, 255),
        max(int(.1 * resize_factor), 1),
        cv2.LINE_AA,
    )

def get_bar_color(error_delta, resize_factor):
    """Return BGR color for bar graph.
    """
    if error_delta <= (3 * resize_factor):
        return (34,139,34) # green
    elif error_delta <= (6 * resize_factor):
        return (0,255,255) # yellow
    else:
        return (0,0,255) # red
