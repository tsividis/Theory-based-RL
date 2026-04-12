"""
profile.py
-----

A time profiler decorator.

    Inspired from:
    ttps://towardsdatascience.com/how-to-profile-your-code-in-python-e70c834fad89

    How to use:
        >>> @profile(sort_by='cumulative', strip_dirs=True)
        >>> def fun():
        >>>     print "Do something"

    Output
        The output will be written in fun.prof in the working directory.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import csv
from functools import wraps
import gc
import os
import sys
import time


# Third party
from absl import app
from absl import logging
from absl import flags
import cProfile
import numpy as np
import pstats
import psutil

FLAGS = flags.FLAGS

#####################
#                   #
#      Profile      #
#                   #
#####################


def get_size(obj, seen=set(), parent="EMPA", current_sizes={}):
    """Recursively finds size of objects"""

    def clean(name):
        return name.replace("<class '", "").replace("'>", "")

    obj_id = id(obj)

    if type(obj) == np.ndarray:
        return obj.nbytes, current_sizes

    if obj_id in seen:
        return 0, current_sizes

    seen.add(obj_id)
    size = sys.getsizeof(obj)

    if isinstance(obj, dict):
        for k in obj.keys():
            size_key, current_sizes = get_size(obj[k], seen, parent, current_sizes)
            size_value, current_sizes = get_size(k, seen, parent, current_sizes)
            size += size_key + size_value

            if not hasattr(obj[k], "__dict__"):
                name = clean(parent + "." + str(k) + "_" + str(obj_id))
                current_sizes[name] = size_key + size_value

    elif hasattr(obj, "__dict__"):
        size_dict, current_sizes = get_size(
            obj.__dict__, seen, parent + "." + str(type(obj)), current_sizes
        )
        size += size_dict

    elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
        try:
            for i in obj:
                size_i, current_sizes = get_size(i, seen, parent, current_sizes)
                size += size_i
        except Exception as e:
            # logging.info(e)
            pass

    if hasattr(obj, "__dict__"):
        name = parent + "." + str(type(obj))
        name = clean(name)
        current_sizes[name + "_" + str(obj_id)] = size

    return size, current_sizes


def measure_object_sizes(Object, step):
    s, sizes = get_size(Object, set(), "", {})
    logging.info("SIZE" + str(s))
    filename = "experiments/{}/{}/{}/{}/memory_metrics.csv".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
    )
    if not os.path.exists(filename):
        cols = ["object", "memory", "step"]
        with open(filename, "a") as f:
            csv.writer(f).writerow(cols)

    logging.info("File creation")
    for key, value in sizes.items():
        vals = [key, value, step]
        with open(filename, "a") as f:
            csv.writer(f).writerow(vals)
    logging.info("done")


def measure_performance():
    def measure_memory(sleep=False):
        """Measures the memory at a given moment and returns real and virtual memory
        used (in GB), it also garbage collects before so that the estimation
        is a little bit metter

        Returns
        -------
        tuple
            Real and virtual memory allocated at the moment
        """
        sleep = False
        if sleep:
            time.sleep(0.25)
        gc.collect()
        if sleep:
            time.sleep(1)
        gb_units = 1e9 if sys.platform == "darwin" else 1e6
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        rss = memory_info.rss / gb_units
        vms = memory_info.vms / gb_units

        return rss, vms

    def write_profiling_csv_file(func, rss_1, vms_1, rss_2, vms_2, t):
        filename = "experiments/{}/{}/{}/{}/f_metrics.csv".format(
            FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
        )

        if not os.path.exists(filename):
            cols = [
                "module",
                "function",
                "total memory before",
                "total memory after",
                "net memory gain",
                "real memory before",
                "virtual memory before",
                "real memory after",
                "virtual memory after",
                "time elapsed",
            ]
            with open(filename, "a") as f:
                csv.writer(f).writerow(cols)

        memory_before = rss_1 + vms_1
        memory_after = rss_2 + vms_2
        vals = [
            func.__module__,
            func.__name__,
            memory_before,
            memory_after,
            memory_after - memory_before,
            rss_1,
            vms_1,
            rss_2,
            vms_2,
            t,
        ]

        with open(filename, "a") as f:
            writer = csv.writer(f)
            writer.writerow(vals)

    def inner(func):
        @wraps(func)
        def wrapper(*args, **kw):
            rss_1, vms_1 = measure_memory()
            ts = time.time()
            result = func(*args, **kw)
            te = time.time()
            t = str((te - ts) * 1000)
            rss_2, vms_2 = measure_memory(sleep=True)

            write_profiling_csv_file(func, rss_1, vms_1, rss_2, vms_2, t)
            return result

        return wrapper

    return inner


def log_game_score(
    experiment_timestep,
    episode,
    episode_score,
    timestep_episode,
    best_score,
    accumulated_score,
):

    filename = "experiments/{}/{}/{}/{}/game_score_{}.csv".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id, FLAGS.experiment_id
    )

    # We have human max score data reported every 15 seconds.
    if not os.path.exists(filename):
        cols = [
            "experiment_timestep",
            "episode",
            "episode_score",
            "timestep_episode",
            "best_score",
            "accumulated_score",
        ]
        with open(filename, "a") as f:
            csv.writer(f).writerow(cols)

    vals = [
        experiment_timestep,
        episode,
        episode_score,
        timestep_episode,
        best_score,
        accumulated_score,
    ]
    with open(filename, "a") as f:
        csv.writer(f).writerow(vals)

def log(text):
    filename = "experiments/{}/{}/{}/{}/gamelog_{}.log".format(
        FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id, FLAGS.experiment_id
    )
    if not os.path.exists(filename):
        f = open(filename, "w")
    else:
        f = open(filename, "a")
    f.write(text + "\n")
    print(text)
    f.close()

def profile(
    output_file=None,
    sort_by="cumulative",
    lines_to_print=None,
    strip_dirs=False,
    tmp_path=False,
):
    """A time profiler decorator.
    Inspired by and modified the profile decorator of Giampaolo Rodola:
    http://code.activestate.com/recipes/577817-profile-decorator/
    Args:
        output_file: str or None. Default is None
            Path of the output file. If only name of the file is given, it's
            saved in the current directory.
            If it's None, the name of the decorated function is used.
        sort_by: str or SortKey enum or tuple/list of str/SortKey enum
            Sorting criteria for the Stats object.
            For a list of valid string and SortKey refer to:
            https://docs.python.org/3/library/profile.html#pstats.Stats.sort_stats
        lines_to_print: int or None
            Number of lines to print. Default (None) is for all the lines.
            This is useful in reducing the size of the printout, especially
            that sorting by 'cumulative', the time consuming operations
            are printed toward the top of the file.
        strip_dirs: bool
            Whether to remove the leading path info from file names.
            This is also useful in reducing the size of the printout
        tmp_path: bool
            Decide whether we want to save output of function in test/profiling/tmp
            directory.
    Returns:
        Profile of the decorated function
    """

    def inner(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if tmp_path:
                directory = "experiments/{}/{}/{}/{}/".format(
                    FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id
                )
                if not os.path.exists(directory):
                    os.makedirs(directory)
                _output_file = directory + "/profile.log".format(
                    FLAGS.experiment_id,
                    func.__name__,
                    FLAGS.game_name,
                    FLAGS.num_timesteps,
                    FLAGS.class_burn,
                )
            else:
                _output_file = output_file or func.__name__ + ".log"

            pr = cProfile.Profile()
            pr.enable()

            retval = func(*args, **kwargs)
            pr.disable()
            pr.dump_stats(_output_file.replace(".log", ".pstats"))
            with open(_output_file, "w") as f:
                ps = pstats.Stats(pr, stream=f)
                if strip_dirs:
                    ps.strip_dirs()
                if isinstance(sort_by, (tuple, list)):
                    ps.sort_stats(*sort_by)
                else:
                    ps.sort_stats(sort_by)
                ps.print_stats(lines_to_print)
            return retval

        return wrapper

    return inner


#####################
#                   #
#        Test       #
#                   #
#####################


@profile(sort_by="cumulative", strip_dirs=True)
def fun():
    arr = []
    for i in range(100):
        for j in range(10):
            arr.append(i + j)


# Main
# -----


def main(argv):
    logging.info("Start")
    fun()
    logging.info("Done")
    logging.info("Look for file: fun.prof")


if __name__ == "__main__":
    logging.set_verbosity(logging.INFO)
    app.run(main)
