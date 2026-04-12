"""
heuristic_constants.py
"""

# NOTE:
# I'd like to do EFFECT_TYPES in this way as well
# But right now they seem too diverse and complicated to just use a dict
# I could maybe make it work if I re-architected the structure of effects
# But I don't think that's worth it right now.
CONDITION_TYPES = {
    "Adjacent": "ADJACENT",
    "Collision": "COLLISION",
    "GridAdjacent": "ADJACENT",
    "GridOverlap": "ADJACENT",
}

# NOTE: Not really useful
CONDITION_CONSTANTS = {
    "ADJACENT": -1,
    "COLLISION": -1,
}

INTERACTION_TYPES = {
    'Contact': ['PhysicsCollision', 'Collision', 'Adjacent', 'GridAdjacent', 'GridOverlap'],
    'Destruction': ['Kill']
}