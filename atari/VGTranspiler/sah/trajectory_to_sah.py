# Standard library
from collections import OrderedDict, defaultdict

# Third Party
from absl import app
from absl import logging
from absl import flags

# Local
from inference.detection_engine import calc_intertemp_properties_last_state
from perception.conncomp.utils import hsv2rgb

FLAGS = flags.FLAGS


def get_window_proportions(step):
    game_w, game_h = step["width"], step["height"]
    screen_bbox = ((0, game_h), (game_w, 0))
    SIZE_DILATION = 1.0
    props = {
        "size": (int(game_w * SIZE_DILATION), int(game_h * SIZE_DILATION)),
        "screen_bounding_box": screen_bbox,
        "height": game_h,
        "width": game_w,
    }
    return props


def convert_trajectory_into_sah(trajectory, sah, **kwargs):
    """Convert interpolated trajectory to list of state-action tuples.

    Args:
        trajectory (list): interpolated trajectory
        sah (list): previous sah which will be updated.
        kwargs (dict): keyword arguments including - label_to_hue, agent_froze and world froze.

    Returns:
        list: list of (state, action) tuples. Previous sah + new (state,action) tuples
    """
    # NOTE(JP):
    # Discard at most the last 5 steps in the SAH.
    # This allows interpolated objects that have been interpolated
    # for max 5 steps to be incorporated into the SAH.
    sah = sah[: -kwargs["update_window"]]

    for timestep in range(len(sah), len(trajectory)):
        step = trajectory[timestep]
        objects = step["objects"]
        props = get_window_proportions(step)
        new_state = {}

        for id, obj in objects.items():
            if id in [0]:
                continue
            if obj["class_id"] in [
                "999"
            ]:  # HACK(JP): Link this to a hyperparameters somewhere
                continue

            x, y, w, h = obj["bounding_box"]
            top_left_x = x
            top_left_y = props["height"] - y
            bottom_right_x = x + w
            bottom_right_y = (props["height"] - y) - h
            bounding_rect = ((top_left_x, top_left_y), (bottom_right_x, bottom_right_y))

            c_x, c_y = obj["centroid"]
            new_position = (c_x, props["height"] - c_y)

            new_color = hsv2rgb(kwargs["label_to_hue"][int(obj["class_id"])], 1, 1)

            # NOTE: new attributes must be inmutable otherwise effect detector will break.
            new_obj = {
                "id": id,
                "class_name": obj["class_id"],
                "name": obj["class_id"],
                "bounding_rect": bounding_rect,
                "position": new_position,
                "color": new_color,
                "age": obj["age"],
                "sprite_hash": obj["sprite_hash"],
                # NOTE(JP): WARNING - Be careful with passing orientation value
                # from perception. Motion breaks because movement is grounded on an
                # object's orentation.
                "orientation": 0.0,
                "bounding_rect_dimensions": (w, h),
                "existence_flag": obj["existence_flag"]
                if "existence_flag" in obj
                else None,
                "extrapolation_step": obj["extrapolation_step"]
                if "extrapolation_step" in obj
                else 0,
                "walking_direction": obj["walking_direction"],
                "direction": obj["walking_direction"],
                "cooldown_timer": obj["steps_since_last_moved"],
                "moved": obj["moved"],
                "acceleration": tuple(obj["acceleration"]),
                "velocity": obj["mean_velocity"] * 100.0,
                "mean_velocity": obj["mean_velocity"] * 100.0,
                "interpretable_velocity": obj["interpretable_velocity"] * 100.0,
                "enough_evidence_to_extrapolate_in_collision": obj["enough_evidence_to_extrapolate_in_collision"],
                "area_anomaly": obj["area_anomaly"],
                "deceleration": obj["deceleration"],
                "max_velocity": obj["max_velocity"],
            }

            new_state[id] = new_obj

        # Add non perceived objects
        for non_perceived_object in kwargs["non_perceived_objects"]:
            new_state[non_perceived_object["id"]] = non_perceived_object

        # An ordered dict is used to control the order in which objects are displayed
        # in VGDL game. The biggest object goes and the back and the smallest in the front.
        ordered_state = OrderedDict(
            sorted(
                new_state.items(),
                key=lambda x: x[1]["bounding_rect_dimensions"][0]
                * x[1]["bounding_rect_dimensions"][1],
                reverse=True,
            )
        )

        state = {
            "instances": ordered_state,
            "props": props,
            "lives": trajectory[timestep]["lives"],
            "reward": trajectory[timestep]["reward"],
            "done": trajectory[timestep]["done"],
            "num_episode": trajectory[timestep]["num_episode"],
            "timestep": timestep,
            "dead_sprites": [],
            "running": True,
            "won": False,
            "lost": False,
            "ground_truth_conditions": defaultdict(set),
            "ground_truth_effects": defaultdict(set),
            "agent_frozen": kwargs["agent_frozen"],
            "world_frozen": kwargs["world_frozen"],
        }
        action = trajectory[timestep]["action"]
        sah.append((state, action))
        calc_intertemp_properties_last_state(sah)

    return sah


def main(argv):
    raise NotImplementedError


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
