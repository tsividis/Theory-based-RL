"""(NOT WORKING)
Translates between OpenAI gym actions and VGDL actions.
"""

from vgengine.systems import control

# BUG: Fix in a general way. You have to use the gym env action_meaning list to
# do the correct translation.

# gym_to_vgdl = {
#     0: None,  # No-Op
#     1: control.Keyboard.K_SPACE,
#     2: control.Keyboard.K_RIGHT,
#     3: control.Keyboard.K_LEFT,
#     4: control.Keyboard.K_UP,
#     5: control.Keyboard.K_DOWN,
# }

vgdl_to_gym = {v: k for k, v in gym_to_vgdl.items()}


def translate_action(action):
    # HACK(juanpablo): Crashed when action is None and it's supposed to return 0.
    if action == None:
        return 0
    action = int(action)

    if action in gym_to_vgdl:
        return gym_to_vgdl[action]
    elif action in vgdl_to_gym:
        return vgdl_to_gym[action]

    # Couldn't translate, pass through.
    # TODO(revalo): Maybe better error handling here?
    return action
