from IPython import embed
from collections import defaultdict

# Threshold for inference detection algo. See below
INTERSECT_THRESHOLD = .9
BLUR_RADIUS = 0

class Rules_Theory:
    '''
    The Rules_Theory class stores information about the incidence of conditions and effects, as
    from the state action history. The theory is then generated dynamically, using all past available
    data (as opposed to updated).
    '''

    def __init__(self):
        # initialize various mappings to store to facilitate computation
        self.timestep_to_conditions = defaultdict(list)
        self.conditions_to_timesteps = defaultdict(set)
        self.timestep_to_effects = defaultdict(list)
        self.effects_to_timesteps = defaultdict(set)
        self.condition_to_effects = defaultdict(list)
        self.effect_to_conditions = defaultdict(list)
        self.effects_set = set()
        self.conditions_set = set()


    def update_timestep(self, timestep, conditions, effects):
        '''
        Must be called on every timestep, with the relevant conditions and effects identified
        during that timestep. Updates internal datastructures to reflect new information. Note that
        the inference algorithm, as it stands, only uses a subset of the updated datastructures.
        '''
        # build the timestep -> conditions/effects mapping
        self.timestep_to_conditions[timestep] = conditions
        self.timestep_to_effects[timestep] = effects

        for condition in conditions:
            # add each condition to the conditions_set
            self.conditions_set.add(condition)

            # build the condition -> set(timesteps) mapping
            self.conditions_to_timesteps[condition].add(timestep)


            for effect in effects:
                # build the condition -> effects mapping (identified at each timestep)
                self.condition_to_effects[condition].append((effect, timestep))

                # build the effects -> conditions mapping (identified at each timestep)
                self.effect_to_conditions[effect].append((condition, timestep))

        for effect in effects:
            # build the effects set
            self.effects_set.add(effect)

            # build the effect -> set(timesteps) mapping
            self.effects_to_timesteps[effect].add(timestep)

    def run_blur(elem_to_timestep, blur_radius=BLUR_RADIUS):
        '''
        Runs a blur function on a {element->set(timesteps)} data structure with a given blur radius.
        '''

        blurred_mapping = {}
        for elem, elem_timesteps in elem_to_timestep.items():
            blurred_set = set()
            for timestep in elem_timesteps:
                for blurred_step in range(timestep - BLUR_RADIUS, timestep + BLUR_RADIUS + 1):
                    blurred_set.add(blurred_step)
            blured_mapping[elem] = blurred_set

        return blurred_set


    def generate_theory(self):
        '''
        Called once after the update_timesteps calls, to generate and return the theory. This
        reflects the core inference algorithm.

        Algorithm: For a given effect-condition pair, we check if the (|E intersect C| / |C|) > Threshold,
        where E is the set of timesteps where the effect was expressed, and C is the set of timesteps
        where the condition was expressed.
        '''
        # assuming length 1 conjuncts!
        bindings = []
        for effect in self.effects_set:
            max_cond_intersection_pct = 0
            max_effect_intersection_pct = 0

            curr_effect_timesteps = self.effects_to_timesteps[effect]

            # loop through each effect-condition pairing
            for condition in self.conditions_set:
                curr_condition_timesteps = self.conditions_to_timesteps[condition]

                # calculates (|E intersect C| / |C|)
                cond_intersect_pct = float(len(curr_condition_timesteps.intersection(curr_effect_timesteps))) / len(curr_condition_timesteps)

                # calculates (|E intersect C| / |E|)
                effect_intersect_pct = float(len(curr_condition_timesteps.intersection(curr_effect_timesteps))) / len(curr_effect_timesteps)

                # check against threshold, append to bindings
                if cond_intersect_pct > INTERSECT_THRESHOLD:
                    bindings.append((condition, effect))

        return bindings

class Condition_Repr:
    '''
    The Condition Representation class is our structure for inferred conditions. Each condition
    is has a name (i.e. Adjacent, Collision) and an array of parameters (i.e. Blue_Object, Red_Object).
    The condition is hashed via its name and the parameters (ordering of parameters matters).
    '''

    def __init__(self, name, params):
        self.name = name
        self.params = params
        self.assertion_about_state = {} ## this should always stay empty. TODO: remove checks for assertion about state in learn_theory()
        self.hash = hash(self)

    def __repr__(self):
        return '{}: {}'.format(self.name, str(self.classes))

    def event(self):
        return '{}: {}'.format(self.name, str(self.params))

    @property
    def objects(self):
        return [p.id for p in self.params]

    @property
    def classes(self):
        return [p.class_name for p in self.params]

    def __hash__(self):
        return hash((self.name, str(self.classes)))

    def __eq__(self, other):
        return self.hash == other.hash

    def same_event(self, other):
        return self.name==other.name and self.classes==other.classes

    def check_for_locality(self, effect):
        id_check = any([obj in self.objects for obj in effect.all_timestep_objects])

        try:
            class_check = set(effect.classes).intersection(set(self.classes)) != set()
        except TypeError:
            class_check = True

        return id_check and class_check




class Effect_Repr:
    '''
    The Effect Representation class is our structure for inferred effects. Each effect
    is has a name (i.e. Teleport, Clone) and an array of parameters (i.e. Blue_Object, Red_Object).
    The effect is hashed via its name and the parameters (ordering of parameters matters).
    '''

    def __init__(self, name, params):
        self.name = name
        self.params = params
        self.effect = name  # TODO: Eventually change the name to some incremental naming structure.
        self.all_timestep_objects = set()
        self.hash = hash(self)

    def __repr__(self):
        # return '{}: {}'.format(self.name, str(self.classes))
        return self.event()

    def event(self):
        return '{}: {}'.format(self.name, str(self.params))

    @property
    def objects(self):
        if hasattr(self.params[0], 'id'):
            return [self.params[0].id]
        else:
            return self.params ## TODO: This isn't what you want in the case of, say, a SpawnAtLocation.

    @property
    def classes(self):
        if hasattr(self.params[0], 'class_name'):
            return [self.params[0].class_name]
        else:
            return self.params[0]

    def __hash__(self):
        return hash((self.name, str(self.params[0])))

    def __eq__(self, other):
        return self.hash == other.hash

    def same_event(self, other):
        return self.name == other.name and self.classes == other.classes
