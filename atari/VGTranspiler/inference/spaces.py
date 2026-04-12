
class Space:
    __init__(self, *args, **kwargs):
        self.name = ''
        if 'name' in kwargs:
            self.name = kwargs['name']

class Categorical(Space):
    __init__(self, values, *args, **kwargs):
        assert type(values) == list , "Categorical takes a list of options"
        # the possible values this categorical thing can take
        self.values = values
        super(Categorical, self).__init__(*args, **kwargs)

    def __repr__(self):
        return 'Categorical space. values: {}'.format(str(self.values))

class Numerical(Space):
    """
    for spaces with a natural numerical ordering
    """
    __init__(self, minimum, maximum, *args, **kwargs):
        # the minimum and maximum values of this space, inclusive
        self.min = minimum
        self.max = maximum
        super(Numerical, self).__init__(*args, **kwargs)

    def __repr__(self):
        return self.__class__.__name__ + ' space. min: {}, max: {}'.format(self.min, self.max)

class Continuous(Numerical):
    __init__(self, minimum, maximum, *args, **kwargs):
        super(Continuous, self).__init__(minimum, maximum, *args, **kwargs)

class Discrete(Numerical):
    __init__(self, minimum, maximum, *args, **kwargs):
        assert type(minimum) == int , 'Discrete space must have integer minimum'
        assert type(maximum) == int , 'Discrete space must have integer maximum'
        super(Discrete, self).__init__(minimum, maximum, *args, **kwargs)

class Cross(Space):
    """
    A space which is a cross product of two or more subspaces.
    """
    __init__(self, spaces, *args, **kwargs):
        assert type(spaces) == list or type(spaces) == tuple, 'Cross needs a list/tuple of spaces.'
        for s in spaces:
            assert type(s) == Space , 'list must be of spaces! offeder: {}'.format(s)
        self.spaces = spaces
        super(Cross, self).__init__(*args, **kwargs)

    def __repr__(self):
        return 'Cross product of the following spaces: ' + ' x '.join([sp.__repr__() for sp in self.spaces])

class FunctionWithArgs(Space):
    """
    A space to reprsent a function like Adjacent(class1, class2, dist),
        where the arguments are a cross product of subspaces.
    """
    __init__(self, name, fn_arguments_space, *args, **kwargs):
        assert type(fn_arguments) == Space, 'arguments_space must be a space.'
        self.fn_arguments = fn_arguments_space
        super(FunctionWithArgs, self).__init__(*args, name=name, **kwargs)

    def __repr__(self):
        return 'Function {} with this as the argument space: {}'.format(self.name, self.fn_arguments)



class IndependentVector(Space):
    """
    A space which is a list of subspaces, all independent from each other
        and thus independently modifiable and sampleable.
    """
    __init__(self, spaces, *args, **kwargs):
        assert type(spaces) == list, 'Vector of spaces should be a list'
        self.spaces = spaces
        super(IndependentVector, self).__init__(*args, **kwargs)

