import spaces

# this is the space of possible VGDL2 games
hypothesis_space = None

# everything else is a subspace, but still accessible for import if you want
# note that we depart slightly from the game description structure:
#   - actionsets go under the class (never shared)
#   - no class heirarchy here, but will need to generate one for things which use GridMove
#   - groups weren't implemented so we're ignoring them

# map of actions to their argument hypothesis spaces
action_to_space = {
    'GridMove': spaces
}

list_of_classes = ['Player', 'Bullet']

class_space = None #TODO

# for now, assume one condition only per rule
condition_space = spaces.Categorical([
    spaces.FunctionWithArgs('Adjacent',
        spaces.Cross(spaces.Categorical(list_of_classes), spaces.Categorical(list_of_classes), spaces.Discrete(0, 80))),

])

effects_space = 

all_rules_space = spaces.Cross((condition_space, effects_space))

# pretending known number of rules for now: 3
rule_space = [all_rules_space for i in range(3)]

hypothesis_space = {
    'classes': class_space,
    'rules': rule_space,
}