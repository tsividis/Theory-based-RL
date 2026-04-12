#####################
#                   #
#      IMPORTs      #
#                   #
#####################
import os
import time
from datetime import datetime
import matplotlib

matplotlib.use("TKAgg")
import matplotlib.pyplot as plt

# logging.info('matplotlib: {}'.format(matplotlib.__version__))
# logging.info(matplotlib.get_backend())
import numpy as np
import pickle
import time

# Third party
from absl import app
from absl import flags
from absl import logging

FLAGS = flags.FLAGS


class Grapher(object):
    """An Object that generates graphs out of a given input.

    Attributes:
        x: data for x variable
        y: data for y variable
        x_label: name of x series
        y_label: name of y series
        graph_title: title of the graph
    """

    def __init__(self):
        """Constructor"""
        self.env = FLAGS.env
        self.game_name = FLAGS.game_name
        self.date = FLAGS.date
        self.experiment_id = FLAGS.experiment_id
        self.experiment_outpath = FLAGS.experiment_outpath
        self.x = []
        self.y = []
        self.x_label = ""
        self.y_label = ""
        self.title = ""
        self.parent_dir = "./experiments/{}/{}/{}/{}/".format(
            self.env, self.game_name, self.date, self.experiment_id
        )
        self.score = []
        self.ts = []
        self.elapsed_time = []
        self.t0 = time.clock()
        self.total_elapsed_time = 0
        self.max_score = 0
        self.max_score_time = 0

    def update_grapher(self, reward, timestep):
        if len(self.score)>1:
            self.score.append(reward + self.score[-1])
        else:
            self.score.append(reward)
        self.ts.append(timestep)
        self.total_elapsed_time = time.clock() - self.t0
        self.elapsed_time.append(self.total_elapsed_time)
        if self.score[-1] > self.max_score:
            self.max_score = self.score[-1]
            self.max_score_time = self.ts[-1]

        # if timestep % 30 == 0:
        #     parent_dir = "./experiments/{}/{}/{}/{}/".format(
        #         self.env, self.game_name, self.date, self.experiment_id
        #     )
        #     pickle_path = parent_dir
        #     with open(pickle_path + "ts.pkl", "wb") as f:
        #         pickle.dump(self.ts, f)
        #     with open(pickle_path + "score.pkl", "wb") as g:
        #         pickle.dump(self.score, g)

    def save_line_graph(self, x, y, x_label, y_label, title):
        graphs_path = self.parent_dir + "/graphs"
        if not os.path.exists(graphs_path):
            os.makedirs(graphs_path)

        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.plot(x, y)
        graph_name = graphs_path + "/score_graph_{}_{}_{}.png".format(
            self.game_name, self.date, self.experiment_id
        )
        plt.savefig(graph_name)

    def deltas_class_graph(self, experiment_id_path):
        # Graph class_to_Deltas dictioanry stored in a pickle, needs cleaning:
        folder_path = experiment_id_path
        pickle_path = folder_path + "/graphs.pickle"
        outpath = folder_path + "/error_graphs"
        if not os.path.exists(outpath):
            os.makedirs(outpath)

        with open(pickle_path, "rb") as handle:
            errors_dict = pickle.load(handle)

        game_hist = []
        for class_id in errors_dict.keys():
            class_hist = []
            timesteps = []
            for ts, class_info in errors_dict[class_id].items():
                class_hist.append(errors_dict[class_id][ts]["delta"])
                game_hist.append(errors_dict[class_id][ts]["delta"])
                timesteps.append(ts)
            # if class_id == '7':
            #     debug='mas'
            class_outpath = "{}/class_{}".format(outpath, class_id)
            # if not os.path.exists(class_outpath):
            #         os.makedirs(class_outpath)

            plt.cla()
            n, bins, patches = plt.hist(
                x=class_hist,
                bins=200,
                color="#0504aa",
                alpha=0.7,
                rwidth=0.85,
                range=(0, 40),
            )
            plt.grid(axis="y", alpha=0.75)
            plt.xlabel("Value")
            plt.ylabel("Frequency")
            plt.title(class_id)
            # plt.text(23, 45, r'$\mu=15, b=3$')
            maxfreq = n.max()
            # Set a clean upper y-axis limit.
            plt.ylim(ymax=300)
            # plt.xlim(xmax=200, xmin=-20)
            # if class_id == '7':
            #     plt.show()

            # plt.show()
            plt.savefig("{}/histogram_class_{}.png".format(outpath, class_id))
            plt.cla()

            plt.title("Errors for class " + class_id)
            plt.xlabel("Timestep")
            plt.ylabel("Errors")
            plt.plot(timesteps, class_hist, color="green")
            plt.savefig("{}/time_series_class{}.png".format(outpath, class_id))
            plt.cla()

        plt.cla()
        n, bins, patches = plt.hist(
            x=game_hist,
            bins=200,
            color="#0504aa",
            alpha=0.7,
            rwidth=0.85,
            range=(0, 40),
        )
        plt.grid(axis="y", alpha=0.75)
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.title("GAME ERROS FOR ALL CLASSES")
        # plt.text(23, 45, r'$\mu=15, b=3$')
        maxfreq = n.max()
        # Set a clean upper y-axis limit.
        plt.ylim(ymax=2000)
        # plt.xlim(xmax=200, xmin=-20)
        # plt.show()
        plt.savefig("{}/GAME_histogram.png".format(outpath))

    def get_drawing_info(self):
        return {
            "max_score": self.max_score,
            "max_score_time": self.max_score_time,
            "total_elapsed_time": self.total_elapsed_time,
        }

# Main
# -----

def main(argv):
    pickle_path = "Test"
    logging.info(pickle_path)
    with open(pickle_path + "ts.pkl", "rb") as f:
        ts = pickle.load(f)
    with open(pickle_path + "reward.pkl", "rb") as g:
        reward = pickle.load(g)

    plt.title("Game Score")
    plt.xlabel("Timestep")
    plt.ylabel("Score")
    plt.plot(ts, reward)
    graph_name = pickle_path + "/score_graph.png"
    plt.savefig(graph_name)


if __name__ == "__main__":
    # logging.set_verbosity(logging.DEBUG)
    # app.run(main)
    pickle_path = "/Users/alfredomendez/Code/tbrl/VGTranspiler/experiments/Pong/2021.04.30/20210430_08593789"
    logging.info(pickle_path)
    with open(pickle_path + "/ts.pkl", "rb") as f:
        ts = pickle.load(f)
    with open(pickle_path + "/reward.pkl", "rb") as g:
        reward = pickle.load(g)

    plt.title("Game Score")
    plt.xlabel("Timestep")
    plt.ylabel("Score")
    plt.plot(ts, reward)
    graph_name = pickle_path + "/score_graph.png"
    plt.savefig(graph_name)
