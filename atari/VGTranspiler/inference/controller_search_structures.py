"""
controller_search_structures.py
-----
Custom structures used in controller_search.py
"""

# Third party
from absl import app
from absl import flags
from absl import logging

PRESS_TYPE_CODES={
    0: "START",
    1: "WHILE",
    2: "END",
}

class Param(object):
    def crystallize(self, classes):
        pass

    def set_object(self, game_object):
        self.game_object = game_object


class DiscreetParam(Param):
    def __init__(self, options):
        super(DiscreetParam, self).__init__()

        self.options = options

    def __iter__(self):
        return iter(self.options)

    def __repr__(self):
        msg="""{}""".format(
            self.options
        )
        return msg

class ClassParam(DiscreetParam):
    def __init__(self):
        super(ClassParam, self).__init__([])

    def crystallize(self, classes):
        self.options = list(classes)

    def __repr__(self):
        msg="""{}""".format(
            self.options
        )
        return msg

class ForceParam(DiscreetParam):
    """This parameter is a function of the mass of the object.
    """

    def __init__(self, multipliers=[1], sign=1):
        super(ForceParam, self).__init__(multipliers)
        self.sign = sign

    def __iter__(self):
        for option in self.options:
            yield self.sign * option

    def __repr__(self):
        msg="""{}""".format(
            self.sign
        )
        return msg

class VelocityParam(DiscreetParam):
    """This parameter is not a function of the mass of the object.
    """

    def __init__(self, multipliers=[1], sign=1):
        super(VelocityParam, self).__init__(multipliers)
        self.sign = sign

    def __iter__(self):
        for option in self.options:
            yield self.sign * option

    def __repr__(self):
        msg="""{}""".format(
            self.sign
        )
        return msg

class Function(object):
    def __init__(self, name, params=[], action_sets=[]):
        self.name = name
        self.params = params
        self.action_sets = action_sets

    def param_space(self, params):
        if len(params) == 0:
            yield []
        elif len(params) == 1:
            for value in params[0]:
                yield [value]
        else:
            for value in params[0]:
                for rest in param_space(params[1:]):
                    yield [value] + rest

    def serialize(self, game_object):
        for param in self.params:
            param.set_object(game_object)

        for param in self.param_space(self.params):
            yield {"name": self.name, "params": param}

    def __repr__(self):
        msg="""<{}> name: {}, params: {}""".format(
            self.__class__.__name__,
            self.name,
            list(self.param_space(self.params))
        )
        return msg


class PressType(object):
    START = 0
    WHILE = 1
    END = 2


class Mapping(object):
    def __init__(self, inputs, actions, press_type=PressType.START):
        if isinstance(inputs, list):
            self.inputs = inputs
        else:
            self.inputs = [inputs]

        if isinstance(actions, list):
            self.actions = actions
        else:
            self.actions = [actions]

        self.press_type = press_type

        if len(self.actions) > 1:
            raise NotImplementedError("Only one action supported per mapping.")

    def serialize(self, game_object):
        action = self.actions[0]

        for config in action.serialize(game_object):
            yield {
                "inputs": self.inputs,
                "press_type": self.press_type,
                "actions": [config],
            }

    def __hash__(self):
        return hash(str(self.inputs) + str(self.press_type) + str(self.actions))

    def __repr__(self):
        msg="""\n<Mapping> input: {}, press_type: {}, actions: {}""".format(
            self.inputs,
            PRESS_TYPE_CODES[self.press_type],
            self.actions
        )
        return msg


class Action(Function):

    def __repr__(self):
        msg=""" {}: {} """.format(self.name,self.params)
        return msg


class Controller(Function):

    def __repr__(self):
        msg="""<Controller> name: {}, params: {}, action sets: {}""".format(
            self.name,
            list(self.param_space(self.params)),
            self.action_sets
        )
        return msg


class ActionSet(object):
    def __init__(self, mappings=[], continuous_motion=False, shoot=False):
        self.mappings = mappings
        self.continuous_motion = continuous_motion
        self.shoot = shoot

    def serialize(self, name, game_object):
        def mapping_space(mappings):
            if len(mappings) == 0:
                yield []
            elif len(mappings) == 1:
                for value in mappings[0].serialize(game_object):
                    yield [value]
            else:
                for value in mappings[0].serialize(game_object):
                    for rest in mapping_space(mappings[1:]):
                        yield [value] + rest

        for config in mapping_space(self.mappings):
            yield {"name": name, "mappings": config}

    def __repr__(self):
        msg="""
        <ActionSet>
        continuous_motion: {}
        mappings: {}
        """.format(
            self.continuous_motion,
            self.mappings
        )
        return msg


def ListPARAM(values):
    return DiscreetParam(list(values))


def LRUDParam():
    return DiscreetParam(["LEFT", "RIGHT", "UP", "DOWN"])


def LRParam():
    return DiscreetParam(["LEFT", "RIGHT"])


def UDParam():
    return DiscreetParam(["UP", "DOWN"])


def DiscreetRange(start, end, step):
    return DiscreetParam([p for p in range(start, end, step)])


def DiscreetSweep():
    return DiscreetRange(-1000, 1000, 100)


def Constant(k):
    return DiscreetParam([k])


def MoveAction():
    return Action("Move", params=[DiscreetSweep(), DiscreetSweep()])

def param_space(params):
    if len(params) == 0:
        yield []
    elif len(params) == 1:
        for value in params[0]:
            yield [value]
    else:
        for value in params[0]:
            for rest in param_space(params[1:]):
                yield [value] + rest

def main(argv):
    pass

if __name__ == "__main__":
    app.run(main)
