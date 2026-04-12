"""
encode_trajectory.py
----------

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Third Party
from absl import app
from absl import flags
from absl import logging

#####################
#                   #
#     Functions     #
#                   #
#####################

def encode_trajectory(trajectory, object_to_class, state_action_history):
    imagestr_to_number = {}
    number_to_image = {}
    encoded_trajectory = []
    i = 0

    ## grab EOS objects and add them to the trajectory.
    ## assumption that first-state EOS objects are exactly the same as later-on ones.
    first_state = state_action_history[0][0]
    eos_objects = {}
    for key in [k for k in first_state['instances'].keys() if k<-1000]:
        obj = first_state['instances'][key]
        eos_objects[key] = {
            'id': key,
            'bounding_box': obj['bounding_box'],
            'class_name': key,
            'shape_mask_num': "EOS objects don't have a shape_mask_num" #mask_id
        }

    for timestep in range(len(trajectory)):
        state = trajectory[timestep]['objects']
        encoded_timestep = {}
        for id, obj in state.items():
            x, y, w, h = obj['bounding_box']

            shape_mask = obj['segmented_image'][y:y+h, x:x+w]

            str_shape_mask = shape_mask.tostring()

            if str_shape_mask in imagestr_to_number:
                mask_id = imagestr_to_number[str_shape_mask]
            else:
                mask_id = i
                imagestr_to_number[str_shape_mask] = i
                number_to_image[i] = shape_mask
                i += 1


            encoded_timestep[id] = {
                'id': id,
                'bounding_box': obj['bounding_box'],
                'class_name': object_to_class[id],
                'shape_mask_num': mask_id
            }
        for id, eos_object in eos_objects.items():
            encoded_timestep[id] = eos_object
        encoded_trajectory.append(encoded_timestep)

    return (encoded_trajectory, number_to_image)


#####################
#                   #
#        Test       #
#                   #
#####################

"""
How to use
----------
    >>> python
"""


def main(argv):
    logging.debug("Missing test")


if __name__ == "__main__":
    logging.set_verbosity(logging.DEBUG)
    app.run(main)
