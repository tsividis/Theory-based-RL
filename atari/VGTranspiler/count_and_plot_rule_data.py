import matplotlib.pyplot as plt
import os

def main(ax, queries):
    ROOT = '/home/ajay/Downloads/EMPA_expts/0319/pong'
    FILENAME = os.path.join(ROOT, 'gamelog.log')
    QUERIES = queries

    with open(FILENAME) as f:
        in_rules = False
        RL_count = 0
        curr_RL_unknown_count = 0
        unknown_counts = []
        for line in f:
            if in_rules == True:
                if any([q in line for q in QUERIES]):
                    curr_RL_unknown_count += 1

            if "LEARNED RULES" in line:
                in_rules = True
                RL_count += 1
                curr_RL_unknown_count = 0
            if in_rules == True and "******" in line:
                in_rules = False
                unknown_counts.append(curr_RL_unknown_count)

        logging.info(unknown_counts)

        num_RL_steps = list(range(len(unknown_counts)))
        logging.info(num_RL_steps)

        ax.scatter(num_RL_steps, unknown_counts)
        plt.xticks(range(0,len(num_RL_steps),5))
        plt.yticks(range(max(int(max(plt.yticks()[0]))+1, max(unknown_counts)+1)))

if __name__ == "__main__":
    fig, ax = plt.subplots()

    # BALL
    queries = [
        "((Collision: ['1', '5'],), Unknown:"
    ]
    main(ax, queries)

    plt.legend(['Unknown', 'IWC'])
    plt.title('Ball-paddle unknown effect')
    plt.xlabel('Rule learning step')
    plt.ylabel('Number of rules found')
    plt.show()
