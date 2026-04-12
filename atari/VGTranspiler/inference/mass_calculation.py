import numpy as np
import math
from absl import logging
import hashlib

from vgtranspiler.lexicon.vgdl.vgdl_property import BodyType
from controller_search_structures import (
    ForceParam
)

def is_dynamic(theory, class_name):
    try:
        game_object = [s for s in theory.scene._game_objects if s.name == class_name][0]
        return game_object.body_type == BodyType["DYNAMIC"]
    except IndexError:
        return True

def find_dynamic_collisions(detected_conditions, class_name, optimized_classes, theory):
    dynamic_collisions = []
    for t in range(len(detected_conditions)):
        dyn_t = []
        for dc in detected_conditions[t]:
            if dc.name == 'PhysicsCollision':
                class_1 = str(dc.params[0].class_name)
                class_2 = str(dc.params[1].class_name)

                # check if our class is involved
                if class_1 == class_name:
                    other_class = class_2
                elif class_2 == class_name:
                    other_class = class_1
                else:
                    continue

                if is_dynamic(theory, other_class) and other_class in optimized_classes:
                    # other class is dynamic of known mass
                    dyn_t.append(dc)

        # update dynamic collisions at current timestep
        dynamic_collisions.append(dyn_t)

    return dynamic_collisions

def flatten(l):
    return [j for i in l for j in i]

def mag(t):
    return math.sqrt(sum([e**2 for e in t]))

def dfs(class_name, theory):
    def helper(nodes):
        for node in nodes:
            if node["name"] == class_name:
                return node

            if "children" in node and len(node["children"]):
                rv = helper(node["children"])
                if rv:
                    return rv

    return helper(theory.game_desc["descriptions"]["classes"])

def keyboard_controlled(class_name, theory):
    node = dfs(class_name, theory)

    if "controller" not in node['props']:
        return False
    else:
        return 'Keyboard' in str(node['props']['controller']['name'])

def get_mass_from_momentum_conservation(dynamic_cols, sah, class_name, theory):
    masses = []
    for t, dcs in enumerate(dynamic_cols[:-1]):
        if dcs != []:
            for dc in dcs:
                obj1 = (str(dc.params[0].class_name), int(dc.params[0].id))
                obj2 = (str(dc.params[1].class_name), int(dc.params[1].id))

                # find our class
                if obj1[0] == class_name:
                    other_obj = obj2
                    my_obj = obj1
                elif obj2[0] == class_name:
                    other_obj = obj1
                    my_obj = obj2

                # continue if other class is keyboard controlled
                if keyboard_controlled(other_obj[0], theory):
                    continue

                # get mass of other class and velocities
                # TODO (Ajay): find out why KeyError occurs here in some cases
                try:
                    m2 = [c['props']['mass'] for c in theory.game_desc["descriptions"]["classes"] if c['name'] == other_obj[0]][0]
                except KeyError:
                    m2 = 1.0

                try:
                    # TODO(JP): Ajay, does it make sense to fix a bug where we get an
                    # IndexError by moving the next two lines inside of the try/except statement.
                    frame_t = sah[t][0]['instances']
                    frame_tp2 = sah[t+1][0]['instances']
                    v11 = [f['back_velocity'] for c,f in frame_t.items() if f['id']==my_obj[1]][0]
                    v12 = [f['back_velocity'] for c,f in frame_tp2.items() if f['id']==my_obj[1]][0]
                    v21 = [f['back_velocity'] for c,f in frame_t.items() if f['id']==other_obj[1]][0]
                    v22 = [f['back_velocity'] for c,f in frame_tp2.items() if f['id']==other_obj[1]][0]
                except IndexError:
                    continue

                v11 = mag(v11)
                v12 = mag(v12)
                v21 = mag(v21)
                v22 = mag(v22)

                # LOCOM
                if v22 == v21:
                    mass = theory.scene._lexicon.properties['mass'].space._l
                elif v12 == v11:
                    continue
                else:
                    mass = abs(m2 * (v22 - v21) / (v12 - v11))

                    # round to boundary if calculated mass outside range
                    if mass < theory.scene._lexicon.properties['mass'].space._l:
                        mass = theory.scene._lexicon.properties['mass'].space._l
                    elif mass > theory.scene._lexicon.properties['mass'].space._r:
                        mass = theory.scene._lexicon.properties['mass'].space._r
                masses.append(mass)

    if masses != []:
        return np.mean(masses)
    else:
        return theory.scene._lexicon.properties['mass'].space._l

def mutate_mass(theory, mass, class_name):
    for _class in theory.game_desc['descriptions']['classes']:
       if _class['name'] == class_name:
            if _class['props']['body']['name'] == 'Dynamic':
                _class['props']['mass'] = mass

def reset_theory(theory, state_action_history):
    """If we modified a theory with some new controllers, we want to reinitialize
    the scene.
    """
    theory._scene = None
    state, _ = state_action_history[0]
    theory.scene.set_state(state, planner_state=False, create_mode=True)
    # NOTE(JP): WEIRD why does this solve the inconsistency. Why do we need to take a
    # first step so that everything works.
    theory.scene.step(action=None)
    theory.scene.step(action=None)

def run_mass_calculation(sah, class_name, optimized_classes, detected_conditions, theory):
    """calculate mass for given class

    NOTE (Ajay): Currently using assumption that both LEFT and RIGHT stick apply impulses of equal magnitude
    """
    dynamic_cols = find_dynamic_collisions(detected_conditions, class_name, optimized_classes, theory)

    if flatten(dynamic_cols) != []:
        # use momentum conservation from other dynamic objects of known mass
        logging.debug('calculate mass using LOCOM')
        mass = get_mass_from_momentum_conservation(dynamic_cols, sah, class_name, theory)
    else:
        # hardcode mass
        logging.debug('setting mass to 1.0')
        mass = 1.0

    # # NOTE(JP): Setting mass to 1 for now.
    # mass = 1.0

    mutate_mass(theory, mass, class_name)
    reset_theory(theory, sah)

    logging.debug('MASS FOR CLASS {}: {}'.format(class_name, mass))

    return mass
