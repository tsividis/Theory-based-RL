"""
data_collection.py
---
This file contains the code for collecting data from the game.

The data collected is for the following analyses
1. action time measurement
2. stochastic objects
3. spawned objects

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import os
import csv
import sys

# Third party
import numpy as np

#####################
#                   #
#    Functions      #
#                   #
#####################

def record_action_time_measurement(
    game_name,
    experiment_id,
    experiment_step,
    episode,
    episode_step,
    timestamp

):
    """This function records the action time measurement data.
    """
    directory = "experiments/action_time_measurement/{}".format(game_name)

    if not os.path.exists(directory):
        os.makedirs(directory)

    filename = "{}/action_time_measurement_{}.csv".format(
        directory,
        experiment_id
    )

    # We have human max score data reported every 15 seconds.
    if not os.path.exists(filename):
        cols = [
            "experiment_id",
            "game",
            "experiment_step",
            "episode",
            "episode_step",
            "timestamp"
        ]
        with open(filename, "a") as f:
            csv.writer(f).writerow(cols)

    vals = [
        experiment_id,
        game_name,
        experiment_step,
        episode,
        episode_step,
        timestamp
    ]
    with open(filename, "a") as f:
        csv.writer(f).writerow(vals)



def extract_negative_classes(rle):
    KILL_EFFECTS = [
        "killSprite",
        "killSpriteOnLanding",
        "killIfSlow",
        "killIfAlive",
        "killIfFromAbove",
        "killIfHasMore",
        "killIfHasLess",
        "killIfOtherHasMore",
        "killIfOtherHasLess",
    ]

    negative_classes = set()
    for effect in rle._game.collision_eff:
        classes = set([effect[0], effect[1]])

        # Kill effects
        if effect[2].__name__ in KILL_EFFECTS and effect[0] == "avatar":
            negative_classes.update(classes)

        # Negative value effects
        event = effect[3]
        if "value" in event and "avatar" in classes:
            if event["value"] < 0:
                negative_classes.update(classes)

    negative_classes.discard("avatar")
    return negative_classes


def avatar_exists(rle):
    return len(rle._game.sprite_groups["avatar"]) > 0


def extract_agent_position(rle):
    x, y, h, w = rle._game.sprite_groups["avatar"][0].rect
    return (x, y)


def distance_to_agent(agent_pos, object_pos):
    return np.linalg.norm(np.array(agent_pos) - np.array(object_pos))


def record_distance_to_object(
    game_name,
    experiment_id,
    experiment_step,
    episode,
    episode_step,
    object_id,
    object_name,
    color,
    stochastic,
    spawned,
    negative_effect,
    distance_to_empa,
):
    """This function records the action time measurement data."""
    analysis_type = "distance_to_objects"
    directory = "experiments/{}/{}".format(analysis_type, game_name)

    if not os.path.exists(directory):
        os.makedirs(directory)

    filename = "{}/{}_{}.csv".format(directory, analysis_type, experiment_id)

    # We have human max score data reported every 15 seconds.
    if not os.path.exists(filename):
        cols = [
            "experiment_id",
            "game",
            "experiment_step",
            "episode",
            "episode_step",
            "object_id",
            "object_name",
            "color",
            "stochastic",
            "spawned",
            "negative_effect",
            "distance_to_empa",
        ]
        with open(filename, "a") as f:
            csv.writer(f).writerow(cols)

    vals = [
        experiment_id,
        game_name,
        experiment_step,
        episode,
        episode_step,
        object_id,
        object_name,
        color,
        stochastic,
        spawned,
        negative_effect,
        distance_to_empa,
    ]
    with open(filename, "a") as f:
        csv.writer(f).writerow(vals)


def record_distance_to_objects(
    gameFilename, experiment_id, total_game_steps, episodeRecord, rle
):
    if avatar_exists(rle):
        avatar_pos = extract_agent_position(rle)
        for obj in rle._game.getAllObjects().values():
            if obj.is_static:
                continue
            if obj.is_stochastic or obj in rle._game.new_sprites:
                is_negative = False
                for obj_type in obj.stypes:
                    is_negative |= obj_type in rle.negative_classes
                object_pos = (obj.x, obj.y)
                record_distance_to_object(
                    game_name=gameFilename,
                    experiment_id=experiment_id,
                    experiment_step=total_game_steps + rle._game.time,
                    episode=len(episodeRecord),
                    episode_step=rle._game.time,
                    object_id=obj.ID,
                    object_name=obj.name,
                    color=obj.colorName,
                    stochastic=obj.is_stochastic,
                    spawned=obj in rle._game.new_sprites,
                    negative_effect=is_negative,
                    distance_to_empa=distance_to_agent(avatar_pos, object_pos),
                )


def write_negative_classes_to_file(game_name, rle):

    analysis_type = "distance_to_objects"
    directory = "experiments/{}/{}".format(analysis_type, game_name)

    if not os.path.exists(directory):
        os.makedirs(directory)

    filename = "{}/negative_classes.txt".format(directory)

    with open(filename, "w") as f:
        for item in rle.negative_classes:
            # write item to single line
            f.write("%s" % item)
            f.write("\n")
        f.close()
