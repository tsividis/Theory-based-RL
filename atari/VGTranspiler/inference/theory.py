from vgtranspiler.lexicon.conditions import FREEZE_RULE_NAME

from copy import deepcopy

# TODO: import the rest of stuff at the top instead -- import loop problem again I think

"""
Theory class right now is basically for storing a game description and
to make sure we create scene only once, since that's the slow part

"""

def makeAgentKeyboardHelper(classlist):
    """
    * MUTATES input *

    Takes a game desc and replaces the agent with Keyboard,
    so we can input actions that way.
    """
    if not classlist:
        return

    for c in classlist:
        if 'controller' in c['props'] and 'Agent' in c['props']['controller']['name']:
            c['props']['controller']['name'] = 'Keyboard'
        makeAgentKeyboardHelper(c['children'])


class Theory(object):
    def __init__(self, base_desc=None, base_desc_filename='examples/agent_test/agent_test.vgdl'):
        #                           TODO: change this to some empty base file
        self._scene = None

        if base_desc is None:
            # have to read in the file
            self.load_game_desc(base_desc_filename)
        else:
            self.game_desc = base_desc

        # Tracks whether the game description has changed because if so, need to rebuild the scene
        self._scene = None

        self._theory_transpiler = None

    @property # the game description (JSON result of parse_vgdl_file)
    def game_desc(self):
        return self._game_desc

    @game_desc.setter
    def game_desc(self, value):
        self._game_desc = value
        makeAgentKeyboardHelper(self._game_desc['descriptions']['classes'])
        self._scene = None

    @property
    def theory_transpiler(self):
        if self._theory_transpiler is None:
            from vgtranspiler.lexicon import lexicon
            from vgtranspiler.transpiler import VGDLTranspiler

            self._theory_transpiler = VGDLTranspiler(lexicon.new_lexicon())
            self._theory_transpiler.update_lexicon(self.game_desc)

        return self._theory_transpiler


    @property
    def scene(self):
        if self._scene is None:
            self._scene = self.create_scene()
        return self._scene


    @property
    def new_scene(self):
        self._new_scene = self.create_scene()
        return self._new_scene


    # @property
    # def scene(self):
    #     ## if scene is missing, rebuilds it here.
    #     if self._scene is None or self._transpiler is None:
    #         from vgtranspiler.lexicon import lexicon
    #         from vgtranspiler.transpiler import VGDLTranspiler

    #         self._transpiler = VGDLTranspiler(lexicon.new_lexicon())

    #         self._transpiler.update_lexicon(self.game_desc)
    #         self._scene = self._transpiler._build_scene(self.game_desc['props'], [])

    #         ## Just keeps track of rule-name to rule-index mapping
    #         ## so that when we remove rules using remove_rule_nonbreaking, we can access the necessary indices/rulenames for the different scene components which are organized as lists and dicts.
    #         self._rule_mapping = ['Rule'+str(i) for i in range(len(self._game_desc['descriptions']['rules']))]
    #     return self._scene

    def create_scene(self):
        self.theory_transpiler.update_lexicon(self.game_desc)
        return self.theory_transpiler._build_scene(self.game_desc['props'], [])


    def load_game_desc(self, filename):
        from vgtranspiler.transpiler import parse_vgdl_file
        self.game_desc = parse_vgdl_file(filename)

    def remove_all_rules(self):
        # keeps only the freeze rule, which is in every game and is really part of the action set
        self.game_desc['descriptions']['rules'] = [r for r in self.game_desc['descriptions']['rules']\
                if FREEZE_RULE_NAME in r['conditions'][0]['name']]
        self._scene = None

    def copy(self):
        theory_copy = Theory(base_desc=deepcopy(self.game_desc))
        # TODO: missing the setting the state of the scene to the same values as previous scene
        theory_copy._scene = theory_copy.create_scene()
        return theory_copy
