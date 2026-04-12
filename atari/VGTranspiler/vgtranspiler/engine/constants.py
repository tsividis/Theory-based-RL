from absl import flags

FLAGS = flags.FLAGS
flags.DEFINE_float("dt", 0.01, "The timestep size passed on to the physics engine.")
flags.DEFINE_integer("grid_updates", 8, "Number of physics updates for grid games.")

def get_dt():
    return FLAGS.dt

def get_num_physics_updates():
    return FLAGS.grid_updates
