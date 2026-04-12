"""
node.py
------------------------------------
This class is defined in orther to build search problems.

TODO: Getter y setters? use properties.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import namedtuple
import time
import uuid
import hashlib

# Local
from compression import Compress as _Compress

COMPRESS = _Compress()

from helpers import Helpers as _Helpers
import logging

HELPERS = _Helpers()
from vgengine.systems import control

#####################
#                   #
#        Node       #
#                   #
#####################


class Node(object):
    """Atomic structure for search.

    Attributes:
        state: current state.
        action: last action taken to get to this state.
        val: value function of current state.
        parent: parent node (previous state).
        children: set of possible reachable states given the action space.
        level: search tree depth level.
        parent_id: id for parent node.
        children_id: list of ids of children nodes.
        compressed_state: compressed representation of state.
        expanded: true if node has been expanded, false otherwise.
        is_win: true if state is a winning (global or subgoal), false otherwise.
        val_dict: information of heuristic value decomposition.

    Functions:
        simplify_node: Create a simple version of node.
        recover_node: Recover information from state.
    """

    def __init__(
        self,
        state,
        action=None,
        hold_action=None,
        val=None,
        is_win=False,
        parent=None,
        children={},
        level=0,
        id=None,
        parent_id=None,
        children_id=[],
        compressed_state=None,
        val_dict=None,
        loss=False
    ):
        self.state = state
        self.action = action
        self.hold_action = hold_action
        self.val = val
        self.is_win = is_win
        self.parent = parent
        self.children = children
        self.level = level
        self.parent_id = parent_id
        self.children_id = children_id
        self.compressed_state = compressed_state
        self.expanded = False
        self.val_dict = val_dict
        self.loss = loss
        self.id = self.get_hash() if id is None else id


    def simplify_node(self):
        """Get node with compressed state and no pointers.

        Create a simple version of node that doesn't have pointers to other nodes. In
        particular the link to nodes was substituted to for the id string of parent and
        children nodes.

        # TODO: Create new object
        # TODO: This could be done in a more intelligent way
        # TODO: No need to create a new NODE I can operate over this
        # TODO: Is it really necessary to have compressed and state? I dont thinks so.
        # TODO: I'm getting children_id inherited from parent node for some reason.
        """

        # get children's id into list
        # TODO: I have to init children_id it is inheriting it from parent node...
        # TODO: what else can have been iherited that may cause problems.
        self.children_id = []

        for key, child in self.children.iteritems():
            self.children_id.append(child.id)

        # verify it is not root, get parent's id.
        if self.parent is not None:
            self.parent_id = self.parent.id

        # conserver only relevant states, others replace with None.
        # In particular, remove pointers to other Nodes that raise error in json.
        for key in self.__dict__.keys():
            if key not in [
                "id",
                "state",
                "val",
                "action",
                "level",
                "children_id",
                "parent_id",
            ]:  # only keep state
                setattr(self, key, None)  # delete unnecesary values in node

        # reduce state to minimal representation, so we can quickly send through std.
        self.compressed_state, catalogs = COMPRESS.state_reduce(self.state)

        # set state to None
        setattr(self, "state", None)

        return self, catalogs

    def is_node_or_parents_a_win(self):
        """Returns whether the node or any of its parents are a win.
        """
        if self.is_win:
            return True
        elif self.parent is None:
            return False
        else:
            return self.parent.is_node_or_parents_a_win()

    def get_acummulated_values(self):
        """Return a list with the values of the nodes parents and the value
        of the node itself.
        """
        if self.parent is None:
            return [self.val]
        else:
            return self.parent.get_acummulated_values() + [self.val]

    def get_node_aggregated_value(self):
        """
        Get the acummulated value of the node.
        """
        def value_aggregation(values):
            # For now a simple average

            # Root node has no of interest (is current state)
            values = values[1:]

            return sum(values) / len(values)

        values = self.get_acummulated_values()
        return value_aggregation(values)

    def recover_node(self, catalogs):
        """Recover information from state.

        Args:
            catalogs: maps strings to keys.

        #TODO: is it a good idea to only operate over the object.
        """
        self.state = COMPRESS.state_expand(self.compressed_state, catalogs)
        setattr(self, "compressed_state", None)

        # restore
        self.children = {}

    def get_hash(self, action=None):
        """DEPRECATED??
        Hash action state"""
        desc_state = [action]
        for instance in self.state["instances"].values():
            desc_state.append(
                HELPERS.ObjectState(
                    instance["name"],
                    instance["position"][0],
                    instance["position"][1],
                    instance["orientation"],
                )
            )
        # TODO bruted forced hash it can be done better
        return hashlib.sha256(
            str(tuple(desc_state))
        ).hexdigest()  # get hash for action-state

    def __repr__(self):
        msg = """
        <Node>
        Action:{},
        Val:{},
        is_win:{},
        loss:{},
        Level:{},
        Parent_id:{},
        Children_id:{},
        Parent: {},
        children:{},
        expanded:{}
        """.format(
            HELPERS.toKey(self.action),
            self.val,
            self.is_win,
            self.loss,
            self.level,
            self.parent_id,
            self.children_id,
            self.parent is not None,
            self.children.keys(),
            self.expanded,
        )
        return msg


######################
#                    #
#    (de)encoding    #
#                    #
######################


def encode_node(obj):
    """Encode in JSON Node class.
    -------------------------------------
    To use:
    >>> json.dumps(custom_object, default=encode_node)
    """
    if isinstance(obj, Node):  # Object is in fact a Node
        node_dct = obj.__dict__
        node_dct["__Node__"] = True
        return node_dct
    else:  # Object not a Node
        raise TypeError("Unserializable object of type {}".format(type(obj)))


def decode_node(dct):
    """Decode Node class from JSON.

    TODO: Potential error in reconstruction of nodes... I want the ids of
    parents and children not included in this decodification.
    -------------------------------------
    To use:
    >>> json.loads(json_custom_object, object_hook=decode_node)
    """
    if "__Node__" in dct:
        # TODO: Possibly add name of the argument. Bugged me for some hours.
        return Node(
            state=dct["state"],
            action=dct["action"],
            val=dct["val"],
            parent=dct["parent"],
            children=dct["children"],
            level=dct["level"],
            id=dct["id"],
            parent_id=dct["parent_id"],
            children_id=dct["children_id"],
            compressed_state=dct["compressed_state"],
        )
    return dct
