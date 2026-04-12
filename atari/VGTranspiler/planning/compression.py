"""
compression.py
---------
State reduction

This module purpose is to reduce a state's representation (currently a python
dictinoary) to a minimal string/byte representation that can be sent through stdin
and stdout. This way we can optimize communication between master and workers.
Link para hashear state...
https://stackoverflow.com/questions/43562401/using-hashlib-sha256-to-create-a-unique-id-is-this-guaranteed-to-be-unique

https://pypi.org/project/pycrypto/

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
import json
import zlib
import sys


class Compress(object):

    #####################
    #                   #
    #   Public funcs    #
    #                   #
    #####################

    def state_reduce(self, state):
        """
        Reduce representation of state.

        Steps:
        (1) Delete default key-value pairs.
        (2) Use catalogs to map commonly used string to characters.
        (3) Compress string represenation of state using zlib.

        Args:
            state(dict): a state representation of VGDL2.

        Return:
            compressed_state(str): a reduced string representation of a state.
        ----------------------------------

        Use case:
        >>> compressed_state = state_reduce(state)
        """

        # 0. Get catalogs
        c1 = self._get_catalog(state["instances"][next(iter(state["instances"]))])
        c2 = self._get_catalog((state["instances"]))
        c3 = self._get_catalog(state)

        # create catalogs
        catalogs = {"c1": c1, "c2": c2, "c3": c3}

        # 1. Remove defaults
        state = self._del_defaults(state)

        # 2. Apply catalogs
        state["instances"] = self._apply_catalog_val(state["instances"], c1)
        state["instances"] = self._apply_catalog(state["instances"], c2)
        state = self._apply_catalog(state, c3)

        # 3. String compression
        # compressed_state = zlib.compress(json.dumps(state))

        return state, catalogs

    def state_expand(self, compressed_state, catalogs):
        """
        Expand and recover original representation of state.

        Steps:
        (1) Decompress string represenation of state using zlib. Load string to dict.
        (2) Recover original strings using catalogs.
        (3) Recover default key-value pairs.

        Args:
            compressed_state(str): a reduced string representation of a VGDL2 state.
            aux(dict): an example of an original state, used to extract catalogs.

        Return:
            state(dict): original dictionary state representation of VGDL2.

        ------------------------------------------------
        TODO: There has to be a better way to get the catalogs.
        """

        # 0. Get catalogs
        # c1 = self._get_catalog(aux['instances'][next(iter(aux['instances']))])
        # c2 = self._get_catalog((aux['instances']))
        # c3 = self._get_catalog(aux)

        # 1. String decompression
        # state = zlib.decompress(compressed_state)
        # state = json.loads(state)

        # 2. Reverse catalogs
        # state = self._apply_catalog(state,self._invert_dict(c3))
        state = self._apply_catalog(compressed_state, self._invert_dict(catalogs["c3"]))
        state["instances"] = self._apply_catalog(
            state["instances"], self._invert_dict(catalogs["c2"])
        )
        state["instances"] = self._apply_catalog_val(
            state["instances"], self._invert_dict(catalogs["c1"])
        )

        # 3. Restore defaults
        state = self._restore_defaults(state)

        return state

    def compress_nodes(self, nodes):
        """Compress nodes to send through std pipe.

        Args:
            nodes: list of explored nodes (objects).
        Return:
            explored_nodes: dict with compressed node information.
            catalogs: catalogs (instructions) for decompressing node information.
        """
        explored_nodes = {}
        catalogs = {"c1": {}, "c2": {}, "c3": {}}

        for n in nodes:
            explored_nodes[n.id], _catalogs = n.simplify_node()
            for key, c in catalogs.iteritems():
                c.update(_catalogs[key])

        return explored_nodes, catalogs

    #####################
    #                   #
    #    Helper funcs   #
    #                   #
    #####################

    """1. REMOVE DEFAULT VALUES"""

    # TODO: This could be infered given a list.
    DEFAULT_INSTANCE = {"orientation": 0.0, "velocity": [1e-10, 1e-10]}

    def _del_defaults(self, state):
        """
        Deletes key-value pairs that are defaults or irrelevant for instances.

        Args:
            state(dict): a state representation of VGDL2.

        Return:
            state(dict): a state without default key-pair values.
        """

        for instance in state["instances"].keys():
            # del state['instances'][instance]['color']  # delete color
            for k, v in state["instances"][instance].items():
                if k in DEFAULT_INSTANCE.keys() and DEFAULT_INSTANCE[k] == v:
                    del state["instances"][instance][k]  # delete default valued keys

        return state

    def _restore_defaults(self, state):
        """
        Restore key-value pairs that were deleted using del_default(). This function will
        only restore default values not irrelevant ones.

        Args:
            state(dict): a state without default key-pair values.

        Return:
            state(dict): a state representation of VGDL2.
        """
        for instance in state["instances"].keys():
            for k, v in state["instances"][instance].items():
                for k in DEFAULT_INSTANCE.keys():
                    if k not in state["instances"][instance].keys():
                        state["instances"][instance][k] = DEFAULT_INSTANCE[k]
        return state

    """2. MAP TO CATALOGS"""

    def _get_catalog(self, d):
        """Get catalog to map dict's keys to a single character."""
        return {k: str(index) for index, (k, v) in enumerate(d.iteritems())}

    def _apply_catalog(self, d, c):
        """Apply catalog to keys of dict."""
        for k, v in d.items():
            # Safeguard for cases where we see a new object or a certain object dissapears.
            if k in d.keys() and k in c.keys():
                d[c[k]] = d.pop(k)
        return d

    def _apply_catalog_val(self, d, c):
        """Apply catalog to keys of elements in a key."""
        for k, v in d.items():
            for _k, _v in d[k].items():
                d[k][c[_k]] = d[k].pop(_k)
        return d

    def _invert_dict(self, d):
        """Invert key:value pairs to value:key."""
        return {value: key for key, value in d.items()}
