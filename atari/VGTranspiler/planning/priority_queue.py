"""
priority_queue.py
----------
A class that implements a priority queue that pops higher values first.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from Queue import PriorityQueue

########################
#                      #
# ReversePriorityQueue #
#                      #
########################

class ReversePriorityQueue(PriorityQueue):
    """Priority queue that pops higher valuer first"""

    def put(self, tup):
        newtup = tup[0] * -1, tup[1]
        PriorityQueue.put(self, newtup)

    def get(self):
        tup = PriorityQueue.get(self)
        newtup = tup[0] * -1, tup[1]
        return newtup