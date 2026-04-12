from IPython import embed
# from util import *


class State_Action_History:
    '''
    The State_Action_History class stores information about the state and actions provided by perception.
    '''

    def __init__(self, state_action_history):
        # initialize various mappings to store to facilitate computation
        self.sah = state_action_history
        self.timesteps = len(self.sah)

        # list indexed by time holds dictionaries mapping object IDs to object description dictionaries
        self.timestep_to_ids_to_objects = [
            self.sah[time][0]['instances'] for time in range(self.timesteps)]

        # list indexed by time holds list of IDs
        self.timestep_to_ids = [self.sah[time][0]['instances'].keys(
        ) for time in range(self.timesteps)]

        # list of all IDs
        self.all_ids = []
        for ids in self.timestep_to_ids:
            for id in ids:
                if id not in self.all_ids:
                    self.all_ids.append(id)

        # maps ids to a list of object description dictionaries indexed by time
        self.ids_to_objects = {id: [None] *
                               self.timesteps for id in self.all_ids}
        for time in range(self.timesteps):
            ids = self.timestep_to_ids[time]
            for id in ids:
                self.ids_to_objects[id][time] = self.sah[time][0]['instances'][id]

        embed()

    def get_timesteps(self):
        return self.timesteps

    def get_ids_from_timestep(self, timestep):
        return self.timestep_to_ids[timestep]

    def get_object_from_id(self, id):
        return self.ids_to_objects[id]

    def get_object_from_id_and_time(self, id, timestep):
        return self.ids_to_objects[id][timestep]

    def get_objects_for_timestep(self, timestep):
        ids = self.get_ids_for_timestep(timestep)
        return {id: self.get_object_from_id(timestep, id) for id in ids}


class Object_Desc:
    def __init__(self, id, properties):
        self.id = id
        for property, value in properties.items():
            setattr(self, property, value)

    def back_velocity(self):
        if hasattr(self, 'back_velocity'):
            return self.back_velocity


if __name__ == '__main__':
    import argparse
    import pickle

    parser = argparse.ArgumentParser(
        description="Interpret from existing pkl file.")
    parser.add_argument('sah_pickle', type=str,
                        help='pickled state action history file')
    args = parser.parse_args()

    # load the pickled state action history and directly conduct inference
    state_action_history = pickle.load(open(args.sah_pickle, "rb"))
    sah = State_Action_History(state_action_history)
