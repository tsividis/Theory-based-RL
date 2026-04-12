from theory import Theory
import numpy as np
from IPython import embed
import json

# from priors import init_rules_params, sample_rule_effect_params
# from class_priors import init_class_params, sample_classes_params


'''
TODO: Invest in a linter.

generating new theories (Mutator) (only one):
* takes theory to modify
* takes space
* takes what's being held constant -- really a distribution over what parts we want to change (and by how much?)<sup>[1]</sup>
* returns new theories
don't forget: rule order matters and is also something we must learn (later)

* what distributions to use for each of those things (with params unspecified)

Mutator:
* instead of theory takes parameters and distributions which generate theories
* everything else the same
'''



'''
what_to_change = {'class1': ['mass', 'elasticity'],
                  'class2': ['mass', 'elasticity']
                }

theory_param_dict = {'class1':{'mass':1,'elasticity':10},
                'class2':{'mass':5,'elasticity':4}
                }


##this represents the hyperparameters we sample from.
param_dict = {'class1':{'mass':0,'elasticity':0.2}
                'class2':{'mass':1,'elasticity':0.2}
                }
'''
##does the actual sampling, for a single parameter

### IMPORTANT ###
fields_to_distributions = {
    'mass': np.random.normal,
    'elasticity': np.random.beta,
    'rule': np.random.multinomial
}

distributions_to_noise = {
    np.random.normal: lambda (mu, sigma): (mu * .3, 0),
    np.random.beta: lambda (alpha, beta): (1, 1),
    np.random.multinomial: lambda tup: (.04,)*len(tup)
}

def init_params(state):
    ##returns initial parameter vector
    ## Eventually needs to be generated based on what's already in the game (given the percept)

    param_dict = {
    #'Classes': init_class_params(state),
    ## Warning: rules in the transpiler have names like 'Rule0', 'Rule1', so we're doing this for now to avoid naming conflicts.
    'Rules': init_rules_params(state)
    }
    return param_dict

## TODO: obvi change this.
rule_options = [
    {'conditions': [{'name': 'Adjacent', 'params': ['Player', 'Barrier', 50.0], 'sign': 'pos'}], 'effects': [{'name': 'Kill', 'params': ['Barrier']}], 'flag': 1},
    {'conditions': [{'name': 'Adjacent', 'params': ['Player', 'Barrier', 30.0], 'sign': 'pos'}], 'effects': [{'name': 'Kill', 'params': ['Barrier']}], 'flag': 1},
    {'conditions': [{'name': 'Adjacent', 'params': ['Player', 'Barrier', 70.0], 'sign': 'pos'}], 'effects': [{'name': 'Kill', 'params': ['Barrier']}], 'flag': 1},
]

permanent_rules = {
    # json.dumps(rule_options[0], sort_keys=True)
    # SET OF RULE HASH
    # (e.g. hash_rule(rule_options[0]))
}

# def apply_noise(param_obj, mu, sigma):
#     """
#     Takes in a dictionary and applies gaussian noise to every number it can find.
#     """
#     if type(param_obj) in [int, float]:
#         return param_obj + np.random.normal(mu, sigma)

#     if type(param_obj) in [list, tuple]:
#         return type(param_obj)([apply_noise(elt) for elt in param_obj])

#     if type(param_obj) == dict:
#         ret = {}
#         for key, value in param_obj:
#             ret[key] = apply_noise(value)
#         return ret

def param_to_from_array(param_obj, param_vec, outputting_vec):
    """ ** mutates inputs sometimes**
    if outputting_vec == True:
        takes a param_obj (does not mutate) and serializes it into a param_vec
            (which is necessarily mutated)
    else, takes a param_vec made this way, MUTATES IT, and overrides param_obj (MUTATES)

    there are return statements, but don't mind those. they only happen if param_obj is not a dict,
        which is not a case this was designed to be useful for.
    """
    if type(param_obj) in [int, float, np.float64, np.float32]:
        if outputting_vec:
            param_vec.append(param_obj)
        else:
            return param_vec.pop(0)
    elif type(param_obj) in [list, tuple]:
        if outputting_vec:
            for elt in param_obj:
                param_to_from_array(elt, param_vec, outputting_vec)
        else:
            return type(param_obj)([param_to_from_array(elt, param_vec, outputting_vec) for elt in param_obj])
    elif type(param_obj) == np.ndarray:
        if outputting_vec:
            for elt in param_obj:
                param_to_from_array(elt, param_vec, outputting_vec)
        else:
            return np.array([param_to_from_array(elt, param_vec, outputting_vec) for elt in param_obj])
    elif type(param_obj) == dict:
        # print 'param vec' , param_vec
        for key in sorted(param_obj.keys()):
            if 'arguments' == key[-9:]:
                continue
            elif outputting_vec:
                param_to_from_array(param_obj[key], param_vec, outputting_vec)
            else:
                if type(param_obj[key]) == dict:
                    # just keep going and overwriting
                    param_to_from_array(param_obj[key], param_vec, outputting_vec)
                else:
                    # it's going to return something
                    param_obj[key] = param_to_from_array(param_obj[key], param_vec, outputting_vec)
    else:
        print "[WARN]: should never get here! Type was", type(param_obj)

def noise_from_params(param_dict, N):
    """ Given a param_dict (e.g. {'Classes':{'Player':{'mass':(10,1), 'elasticity':(3,3)}}), and
    the precomputed gaussian random noise with stdev=1(from np.random.randn function), returns
    the noise matrix customized for each param type (see distributions_to_noise dictionary)"""
    def stdev_from_params(param_dict, noise_vec=[]):
        if type(param_dict) != dict:
            return

        for key in sorted(param_dict.keys()):
            value = param_dict[key]
            if type(value) in [tuple, list, np.ndarray]:
                if 'Rule' in key:
                    distribution = fields_to_distributions['rule']
                elif 'arguments' == key[-9:]:
                    continue
                elif 'prior' == key[-5:]:
                    distribution = np.random.multinomial
                else:
                    distribution = fields_to_distributions[key]

                noise = distributions_to_noise[distribution](value)
                noise_vec.extend(noise)
            else:
                stdev_from_params(value, noise_vec)
        return noise_vec
    stdev = stdev_from_params(param_dict)
    return np.multiply(N, stdev)

def add_offset_to_params(param_value):
    if min(param_value)<0.:
        offset = min(param_value)-.001
        param_value = tuple([p-offset for p in param_value])
    return param_value

def normalize_params(param_value):
    z = sum(param_value)
    return tuple([p/z for p in param_value])

def sample_param(param_name, param_value):
    ## look up dictionary that maps param_names (e.g., mass) to distributions
    ## e.g., param_value is 0 for mass of class1 in our example.
    ## sample given that, return a theory value to go in the theory vector
    if 'Rule' in param_name:
        rule = {'conditions': [{'name': 'Adjacent', 'params': ['BLUE_object', 'WHITE_object', 50.0], 'sign': 'pos'}], \
        'effects': [sample_rule_effect_params(param_value)], \
        'flag': 1}

        return rule


        '''if fields_to_distributions['rule'] in [np.random.multinomial, np.random.beta]:
            param_value = normalize_params(add_offset_to_params(param_value))
        return rule_options[list(fields_to_distributions['rule'](1, param_value, size=1)[0]).index(1)]
        '''
    elif param_name == 'mass':
        sample = fields_to_distributions[param_name](*param_value)
        if sample < .1: return .1
        elif sample > 1000: return 1000
        return sample
    elif fields_to_distributions[param_name] in [np.random.multinomial, np.random.beta]:
        param_value = add_offset_to_params(param_value)
    elif fields_to_distributions[param_name] in [np.random.normal]:
        param_value = np.clip(param_value, 0, None)

    return abs(fields_to_distributions[param_name](*param_value))

def sample_params(param_dict):
    ##Samples each dimension in this param dict from the appropriate distribution,
    ## returns a theory param dictionary
    theory_param_dict = dict()
    if 'Classes' in param_dict:
        theory_param_dict['Classes'] = dict()
        theory_param_dict['Classes'] = sample_classes_params(param_dict['Classes'])
        for c in param_dict['Classes']:
            theory_param_dict['Classes'][c] = dict()
            for field in param_dict['Classes'][c]:
                theory_param_dict['Classes'][c][field] = sample_param(field, param_dict['Classes'][c][field])
    if 'Rules' in param_dict:
        theory_param_dict['Rules'] = dict()
        for r in param_dict['Rules']:
            theory_param_dict['Rules'][r] = sample_param(r, param_dict['Rules'][r])
    return theory_param_dict

def modify_param_dict():
    ## after you get feedback from error signal, you want to perturb the param_dict
    ## according to your procedure.
    # actually this should go in its own file
    pass

def set_class_field(theory, cl, field, value):
    theory.set_attr_nonbreaking(cl, field, value)
    # for classdict in theory.game_desc['descriptions']['classes']:
    #     if classdict['name'] == cl:
    #         classdict['props'][field] = value

def swap_into_theory(theory, new_theory_param_dict):
    ''' * MUTATES INPUT * (for speed)
    returns new theory based on theory with the parts specified by new_theory_param_dict updated/swapped in
        - (intelligently overrides the correct pieces of the theory)

    has to translate between the format of what to change and the VGDL2 game description JSON.
    '''
    # new_theory = theory.copy(dangerous=True)
    new_theory = theory
    if 'Classes' in new_theory_param_dict:
        from class_priors import swapping_params
        new_theory.remove_class_attributes(swapping_params)
        for c in new_theory_param_dict['Classes']:
            for field in new_theory_param_dict['Classes'][c]:
                set_class_field(new_theory, c, field, new_theory_param_dict['Classes'][c][field])
    if 'Rules' in new_theory_param_dict:
        new_theory.remove_all_rules(exceptions=permanent_rules)
        for name, rule in new_theory_param_dict['Rules'].items():
            new_theory.add_rule_nonbreaking(rule)
    return new_theory


def dotest():
    theory = Theory(base_desc_filename='examples/agent_test/agent_test.vgdl')
    pv = init_params(None)
    tv = sample_params(pv)
    print swap_into_theory(theory, tv).game_desc
