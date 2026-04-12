from IPython import embed

TIMESTEP_LENGTH = 1./15
EFFECT_MISMATCH_WEIGHT = 1.
ERROR_EPSILON = 1.5

def analyze_sah(sah):
    num_timesteps = len(sah)
    for timestep in range(num_timesteps-1):
        lost_instances, new_instances, changed_instances = state_differences(sah[timestep], sah[timestep+1])

def state_differences(previous_state, current_state):
    '''When this deals with a perception module, we CANNOT use keys to track objects (beyond what the perception
    interface tracks). Otherwise we will have error where VGDL thinks Blue transformed to Red is same object,
    and therefore not killed, whereas the perception interface would think that the object had gotten killed.'''

    previous_instances = set(previous_state['instances'])
    current_instances = set(current_state['instances'])

    lost_keys = previous_instances - current_instances
    new_keys = current_instances - previous_instances
    remaining_keys = previous_instances.intersection(current_instances)

    lost_instances = {key: previous_state['instances'][key] for key in lost_keys}
    new_instances = {key: current_state['instances'][key] for key in new_keys}
    changed_instances = {}

    for key in remaining_keys:
        past = previous_state['instances'][key]
        current = current_state['instances'][key]

        for val in joint_keys:
            if val == 'position':
                expected_x = past['position'][0] + past['velocity'][0] * TIMESTEP_LENGTH
                expected_y = past['position'][1] + past['velocity'][1] * TIMESTEP_LENGTH
                if abs(expected_x - current['position'][0]) > ERROR_EPSILON or \
                abs(expected_y - current['position'][1]) > ERROR_EPSILON:
                    changed_instances[key] = (past, current)
            else:
                if past[val] != current[val]:
                    changed_instances[key] = (past, current)

    return lost_instances, new_instances, changed_instances

'''
Functions to identify effect possibilities.
'''
def horizontal_teleport(lost_instances, new_instances, changed_instances):
    def check_single(past, current):
        if past['position'][1] == 0:
            return False
        past_moved_position_y = past['position'][1] + past['velocity'][1] * TIMESTEP_LENGTH
        return abs(past_moved_position_y + current['position'][1]) < ERROR_EPSILON
    for past, current in changed_instances.values():
        if check_single(past, current): return True
    return False

def vertical_teleport(lost_instances, new_instances, changed_instances):
    def check_single(past, current):
        if past['position'][0] == 0:
            return False
        past_moved_position_x = past['position'][0] + past['velocity'][0] * TIMESTEP_LENGTH
        return abs(past_moved_position_x + current['position'][0]) < ERROR_EPSILON
    for past, current in changed_instances.values():
        if check_single(past, current): return True
    return False

def teleport(lost_instances, new_instances, changed_instances):
    def check_single(past, current):
        expected_x = past['position'][0] + past['velocity'][0] * TIMESTEP_LENGTH
        expected_y = past['position'][1] + past['velocity'][1] * TIMESTEP_LENGTH
        return abs(expected_x - current['position'][0]) > ERROR_EPSILON or \
        abs(expected_y - current['position'][1]) > ERROR_EPSILON
    for past, current in changed_instances.values():
        if check_single(past, current): return True
    return False

def pull_with(lost_instances, new_instances, changed_instances):
    def check_pair(past1, current1, past2, current2):
        expected_x = past1['position'][0] + past2['velocity'][0] * TIMESTEP_LENGTH
        return abs(expected_x - current1['position'][0]) < ERROR_EPSILON \
        or past1['position'][0] == current1['position'][0] #pull_with a static object
    for key1 in changed_instances.keys():
        for key2 in changed_instances.keys():
            if key1 != key2:
                past1, current1 = changed_instances[key1]
                past2, current2 = changed_instances[key2]
                if check_pair(past1, current1, past2, current2): return True
    return False

hierarchy_dict = {
    'kill': lambda lost_instances, new_instances, changed_instances: len(lost_instances) > 0,
    'clone': lambda lost_instances, new_instances, changed_instances: len(new_instances) > 0,
    'horizontal_teleport': horizontal_teleport,
    'vertical_teleport': vertical_teleport,
    'teleport': teleport,
    #'pull_with': pull_with
}
