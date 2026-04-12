"""
scene.py
----------

Scene objects are used both to represent the agent's normal environment as well as to represent simulatable scenes in the agent's head. The latter are marked with _simulation=True.

Important notes:
Right now, ground-truth conditions/effects are used by the true environment in order to report to the agent that those events have happened. Once we have perception, we will not be using these, as get_observable_state() will only return object positions -- perception will be responsible for detecting what events have occurred.
NOTE (JP): We want to get the events associated to the number of frames that occur
between actions. Defaulting last_n_timesteos to 15 because that is the ACTION_LIMIT
that we are currently using.

set_state() modifies scene.ground_truth_conditions/effects by resetting all of them. As a result, if you call get_state() on a _simulation scene and tried to request more than ACTION_LIMIT timesteps, you are only guaranteed to get the correct events for the last ACTION_LIMIT timesteps, as only those are properly populated by a _simulation scene.

"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Flags
from absl import flags
FLAGS = flags.FLAGS
from absl import logging

# Utility
import pygame
from vgengine.game import Scene
from cbd.event import EventQueue
from vgdl_object import VGDLObject
from collections import defaultdict
from IPython import embed
import pickle
import copy

# Local
import vgengine
from vgtranspiler.lexicon import vgdl
from vgtranspiler.lexicon.effects import snap_to_grid
import vgtranspiler.engine.constants as constants
from vgdl_object import VGDLObject
from vgengine.game import Scene
from vgengine.systems import control
from vgengine.systems.control import Controller as _Controller

import copy
from IPython import embed

#####################
#                   #
#       scene       #
#                   #
#####################

def quit_game(scene, event):
    if event.key == pygame.K_ESCAPE:
        scene.game.quit()


class BasicScene(Scene):
    """
    This is standard way to create a Scene for a VGDL game. It adds the main systems necessary.

    Adds the appropriate rules to the game given
     the lexicon.

    Able to pass in properties to set for the various systems.
    """

    def __init__(self, lexicon, gravity=(0, 0), grid=False, eos=(5000, 5000), size=(800, 800), fps=60, **kwargs):
        size = int(size[0]), int(size[1])
        super(BasicScene, self).__init__(
                vgengine.systems.graphics.Graphics2D(size),
                vgengine.systems.physics.Physics2D(),
                vgengine.systems.control.Control(),
        )
        # Create State Data Dict to keep track of.
        # Do this before doing anything else.
        self._id2instance = {}
        self._instance2id = {}

        self._props = {'size': size,
                       'gravity': gravity,
                       'eos': eos}

        self.eos = eos
        # Convert EOS from bounds to rect.
        if self.eos and len(self.eos) == 2:
            w, h = self.eos
            self.eos = (-w/2, w/2, -h/2, h/2)

        self._props = {'size': size,
                       'gravity': gravity,
                       'eos': self.eos}

        self.gravity = gravity
        self.lexicon = lexicon
        # Have to keep track of (specifically) rule events, rather than engine generated events
        # such as key presses and pymunk collisions. So, storing them here.
        self.events = EventQueue()
        self._event_handlers = defaultdict(lambda: [])
        self.rules = [] # Rules are added separately from events
        self.dead_sprites = []

        # Basic event handler for closing the window.
        # This isn't default, as you may think.
        self.add_event_handler('quit', lambda scene, event: scene.game.quit())
        self.add_event_handler('keydown', quit_game)

        # Add the rules to the scene.
        # Should I make it possible for adding
        # rules to the lexicon to add them to the scene?
        self.add_rules(*lexicon.rules.values())
        self.add_rules(*lexicon.termination_rules.values())

        # This number is because we actually do the physics in small increments
        #   so that things are never overlapping very much with stuff they can't move through,
        #   and have time to be squeezed back out before the next frame shows anything and conditions run.
        #   The reason for this is so we can can model gridphysics, and it shouldn't break continuous physics
        #   because it effectively just speeds everything up (so adjust your game files).
        self.physics_updates_per_frame = constants.get_num_physics_updates() if grid else 1

        self.fps = fps
        self._running = True
        self._won = False
        self._lost = False
        self._deferred_quit = 0
        # self.fps = 60
        self.observation_history = []
        self.timestep = 0
        ## See docstring for the below structures
        self.ground_truth_physics_conditions = defaultdict(set)
        self.ground_truth_conditions = defaultdict(set)
        self.ground_truth_effects = defaultdict(set)
        self.state = None
        self._simulation=False
        self.agent = None ## Used for maintaining persistent EMPA state across episodes
        self.record_path = "experiments/{}/{}/{}/{}/plan_recordings".format(FLAGS.env, FLAGS.game_name, FLAGS.date, FLAGS.experiment_id)

    @property
    def lexicon(self):
        return self._lexicon

    @property
    def running(self):
        return self._running

    @property
    def won(self):
        return self._won

    @property
    def lost(self):
        return self._lost

    @lexicon.setter
    def lexicon(self, new_lexicon):
        self._lexicon = new_lexicon
        self.collections = self._lexicon.collections.copy()
        self.groups = self._lexicon.groups.copy()

    @property
    def size(self):
        return self.graphics.camera.size

    @size.setter
    def size(self, new_size):
        self._props['size'] = new_size
        self.graphics.camera.size = new_size

    @property
    def gravity(self):
        return self.physics.space.gravity

    @gravity.setter
    def gravity(self, new_gravity):
        self._props['gravity'] = new_gravity
        self.physics.space.gravity = new_gravity

    def get_state(self, last_n_timesteps=15):
        """
        returns the full state of the scene - all instances and their properties.
        """

        instances = {_id: obj.get_state() for _id, obj in self._id2instance.iteritems()}

        ground_truth_conditions, ground_truth_effects = self.extract_events_from_timesteps(last_n_timesteps)

        state = {'props': self._props.copy(), # safely copy things.
                 'instances': instances,
                 'ground_truth_conditions': ground_truth_conditions,
                 'ground_truth_effects': ground_truth_effects,
                 'dead_sprites': self.dead_sprites,
                 'timestep': self.timestep,
                 'running': self._running,
                 'won': self._won,
                 'lost': self._lost
                 }
        return state

    def get_observable_state(self, last_n_timesteps=15):
        """
        Returns only the observable state of the scene.
        """
        instances = {_id: obj.get_observable_state() for _id, obj in self._id2instance.iteritems()}

        ground_truth_conditions, ground_truth_effects = self.extract_events_from_timesteps(last_n_timesteps)

        state = {'props': {'size': self._props['size']}, # what are observable properties of the scene?
                 'instances': instances,
                 'ground_truth_conditions': ground_truth_conditions,
                 'ground_truth_effects': ground_truth_effects,
                 'dead_sprites': self.dead_sprites,
                 'timestep': self.timestep,
                 'running': self._running,
                 'won': self._won,
                 'lost': self._lost
                 }
        return state

    def get_active_state(self, last_n_timesteps=15):
        '''
        Can be used to compare states without using object names
        '''
        instances = {_id: obj.get_active_state() for _id, obj, in self._id2instance.iteritems()}

        ground_truth_conditions, ground_truth_effects = self.extract_events_from_timesteps(last_n_timesteps)

        state = {
            'props': {
                'gravity': tuple(self._props['gravity']),
                'size': tuple(self._props['size'])
            },
            'instances': instances,
            'ground_truth_conditions': ground_truth_conditions,
            'ground_truth_effects': ground_truth_effects,
            'timestep': self.timestep,
            'running': self._running,
            'won': self._won,
            'lost': self._lost
        }
        return state

    def set_state(self, scene_state, create_mode=False, planner_state=True, instance_name=None, continuous_motion=False, **kwargs):
        """
        pass in a dictionary of a Scene State in the format of Scene Description, where instances are keyed by their id.

        Setting create_mode adds instances defined in the state_dict but don't exist in the scene, and removes instances that exist in the scene but are not defined in the state dict.
        """
        # Resetting the gorund truth conditions for new simulated scene.
        ## See docstring for the below structures
        self.ground_truth_physics_conditions = defaultdict(set)
        self.ground_truth_conditions = defaultdict(set)
        self.ground_truth_effects = defaultdict(set)

        ids = set(self._id2instance)

        if 'instances' in scene_state:
            # Remove objects in scene that are not in state being set
            for _id, properties in scene_state['instances'].iteritems():
                # TODO(JP): Deactivated single class update verify that this procedure is safe.
                #           Looks like it is not safe it is causing more inconsistencies.
                # add only instances of relevant class
                # if self._instances_match(instance_name, properties):
                self.set_instance_state(_id, properties, create_mode)
                if _id in ids:
                    ids.remove(_id)
            # Remove objects that were in the scene whose state we didn't set
            if create_mode:
                for _id in ids:
                    self.remove_instance(self._id2instance[_id])
                # Modify controllers and update their walking direction
                self.set_controllers(scene_state, continuous_motion=continuous_motion)

        if 'props' in scene_state:
            # scene_state['props'].update(self._props)
            for prop_name, prop_value in scene_state['props'].iteritems():
                if hasattr(self, prop_name):
                    setattr(self, prop_name, prop_value)

        if planner_state:
            self.dead_sprites = scene_state['dead_sprites']
            self.timestep = scene_state['timestep']
            self._running = scene_state['running']
            self._won = scene_state['won']
            self._lost = scene_state['lost']

    def _instances_match(self, instance_name, properties):
        """
        NOTE(JP): DEPRECATED
        compare properties instance name with given instance name
        """
        if instance_name != None:
            if 'name' in properties and properties['name'] == instance_name:
                return True
            elif properties['class_name'] == instance_name:
                return True
        elif instance_name == None:
            return True
        return False

    def set_instance_state(self, instance_id, instance_state, create_mode=False, continuous_motion=False):
        try:
            instance = self._id2instance[instance_id]
            if instance.name != instance_state["name"]:
                self.remove_instance(self._id2instance[instance_id])
                self.add_instance_from_state(instance_id, instance_state)
            else:
                instance.set_state(continuous_motion=continuous_motion, **instance_state)
                self.physics.space.reindex_shapes_for_body(instance.body)
                instance.shape.cache_bb()
        except KeyError, e:
            if create_mode:
                self.add_instance_from_state(instance_id, instance_state)
            else:
                raise KeyError("Instance with ID=%r not in scene. Use create mode to create/delete instances with state." % instance_id)

    def set_controllers(self, scene_state, continuous_motion=False):
        """Set internal properties of controllers from state.

        Any internal property for controllers should be set here.

        Args:
            scene_state: description of game state.
        ----
        NOTE: Maybe this should go directly inside of the VGDL object. If it has a
        controller component then it should set it with the information from the
        instance.
        """
        def set_velocity(obj, v):
            value = (0.,0.) if continuous_motion==False else v
            setattr(attr.parent, "velocity", value)

        for _id, vgdl_object in self._id2instance.iteritems():
            # iterate over attributes of object
            for name, attr in vgdl_object.__dict__.iteritems():
                # if we have a controller type attribute then copy relevant information to state
                if isinstance(attr, _Controller):
                    kwargs = {}
                    # set all attributes found in state for controller object
                    for k,v in scene_state['instances'][_id].iteritems():

                        # VGDL Object controller parent
                        if hasattr(attr.parent, k):
                            if k == 'velocity':
                                set_velocity(attr.parent, v)
                            else:
                                setattr(attr.parent, k, v)

                        # VGDL Object controller
                        if hasattr(attr, k):
                            setattr(attr, k, v)
                            if k not in ["color", "key", "name", "controller_type", "cooldown"]: # HACK: we are not interested in these attributes
                                kwargs[k] = v
                    attr.reset(**kwargs)

    def add_instance(self, instance, _id=None):
        super(BasicScene, self).add(instance)
        instance_id = _id if _id else id(instance)
        self._id2instance[instance_id] = instance
        self._instance2id[instance] = instance_id
        instance._scene = self
        self.collections[instance.name].append(instance)
        for group_name, group in self.groups.items():
            if group.contains_instance(instance):
                self.collections[group_name].append(instance)
                instance.groups.append(group_name)

    def remove_instance(self, instance):
        super(BasicScene, self).remove(instance)
        if not self._simulation:
            self.dead_sprites.append(instance.get_active_state())
        if instance in self._instance2id:
            instance_id = self._instance2id[instance]
            del self._instance2id[instance]
            if instance_id in self._id2instance: # new line
                del self._id2instance[instance_id]
        self.collections[instance.name].remove(instance)
        for group_name in instance.groups:
            self.collections[group_name].remove(instance)

    def add_instance_from_state(self, instance_id, instance_state):
        try:
            if 'name' in instance_state:
                vgdl_class = self.lexicon.classes[instance_state['name']]
            else:
                vgdl_class = self.lexicon.classes[str(instance_state['class_name'])]
        except KeyError, e:
            print 'name not defined by class'
            raise KeyError('VGDLClass name not defined in state information')

        instance = vgdl_class(**instance_state)
        self.add_instance(instance, instance_id)

    def add_instance_from_class(self, vgdl_class, position, orientation=0):
        instance = vgdl_class(position, orientation)
        self.add_instance(instance)
        return instance

    def add_instance_from_class_with_value(self, vgdl_class, position, orientation, prop=None, value=None):
        """Add an instance of a certain class to the scene. Set an attribute.
        """
        instance = vgdl_class(position, orientation)
        if not prop == None:
            setattr(instance, prop, value)
        self.add_instance(instance)
        return instance

    def add_rules(self, *rules):
        for rule in rules:
            self._add_rule(rule)

    def _add_rule(self, rule):
        '''
        Rules are represented as event handlers in Scenes
        '''
        self.add_event_handler(rule.rule_name, rule.call_back)
        self.rules.append(rule)

    def _handle_events(self):
        super(BasicScene, self)._handle_events()
        # This event loop handles all of the rules triggered from
        # from the main event loop.
        for event in self.events.get():
            for callback in self._event_handlers[event.type]:
                callback(self, event)

    def get_collision_events_from_physics(self):
        """
        All collisions are detected as a Collision event. Additionally, when
        there is a collision where the masks of the two objects allow for
        a physics collision a PhysicsCollision event is also detected.
        """
        def is_collision_allowed(mask1, mask2):
            """Determine if a collision allowed between two masks.
            """
            return bool((mask1 >> 1) & (mask2 >> 1))  # drop right most bit and compare

        for event in self.physics.events._events:
            if event._type == 'collision':
                objects = event.game_objects
                self.ground_truth_conditions[self.timestep].add( ('Collision', tuple(sorted((objects[0].__class__.__name__, objects[1].__class__.__name__)))))

                # If collision is allowed by the masks then we have a physics collision
                if is_collision_allowed(objects[0].mask, objects[1].mask):
                    self.ground_truth_physics_conditions[self.timestep].add( ('PhysicsCollision', tuple(sorted((objects[0].__class__.__name__, objects[1].__class__.__name__)))))

    def reconcile_physics_and_event_conditions(self):
        if self.ground_truth_physics_conditions[self.timestep]:
            if self.timestep not in self.ground_truth_conditions:
                self.ground_truth_conditions[self.timestep] = self.ground_truth_physics_conditions[self.timestep]
            else:
                non_physics_conditions_class_pairs = [(condition[1][0], condition[1][1]) for condition in self.ground_truth_conditions[self.timestep] if len(condition[1])>1]
                for condition in self.ground_truth_physics_conditions[self.timestep]:
                    class_pair = condition[1]
                    if class_pair not in non_physics_conditions_class_pairs:
                        self.ground_truth_conditions[self.timestep].add(condition)
                        non_physics_conditions_class_pairs.append(class_pair)

    def update(self, **kwargs):

        ## Update EMPA
        if (not self._simulation) and self.game and self.game.agent:
            self.game.agent.update(None)

        self.control.update(**kwargs)

        for game_object in self._game_objects:
            game_object.snapshot_position()
            game_object.age += 1

        self.timestep += 1

        for i in range(self.physics_updates_per_frame):
            self.physics.update(dt=constants.get_dt(), **kwargs)

        self.get_collision_events_from_physics()

        # Process grid freezes.
        for game_object in self._game_objects:
            if game_object.grid > 0:
                self.grid_freeze(game_object)

        for rule in self.rules:
            rule(self)
        self._handle_events()

        self.reconcile_physics_and_event_conditions()

        if self._deferred_quit > 0:
            self._deferred_quit += 1

        if self._deferred_quit > 10:
            self._running = False
            if self.game:
                self.game.quit()

        if 'display' in kwargs and kwargs['display']:
            self.graphics.update(**kwargs)

            self.observation_history.append(self.get_observable_state())

            if self.record and self.timestep == self.record:
                self.save_all_histories()

    def save_all_histories(self):
            sah = zip(self.observation_history, [None] * self.record)
            filename = self.record_path + '/state_action_history.p'
            pickle.dump(sah, open(filename, "wb"))

            ground_truth = {'conditions': self.ground_truth_conditions, 'effects': self.ground_truth_effects}
            filename = self.record_path + '/ground_truth.p'
            pickle.dump(ground_truth, open(filename, "wb"))

    def grid_freeze(self, game_object):
            game_object.body.velocity = (1e-10,1e-10)
            game_object.last_move_was_grid = False

            if game_object.relative:
                dx, dy = game_object.position - game_object.last_position

                dx = (game_object.grid * (-1 if dx < 0 else 1)) if abs(dx) >= game_object.grid / 2 else 0
                dy = (game_object.grid * (-1 if dy < 0 else 1)) if abs(dy) >= game_object.grid / 2 else 0

                lx, ly = game_object.last_position
                game_object.position = (lx + dx, ly + dy)
            else:
                game_object.position = snap_to_grid(game_object.position, game_object.grid)

    def step(self, action=None, **kwargs):
        """ ONLY for use when there is no Game object attached to the scene
            --it's probably best to go through that otherwise.
        """
        kwargs['display'] = False
        if not 'fps' in kwargs:
            kwargs['fps'] = self.fps

        # None action implies no key press
        # if action != None:
        self.control.key_press([action])

        self.update(**kwargs)

    def simulate(self, state, action, action_limit, hold_action, hold_limit, **kwargs):
        """Simulate step. Observe new state reached by performing action.

        Args:
            state: start state.
            action: performed action.
            action_limit: only allows for an agent-chosen action every 'action_limit'
                steps; otherwise just steps the physics of the scene forward
            preserve_state: ensures that whatever the state of theory.scene prior to the simulate call
                remains the state afterwards. There's a speed penalty, though, so only
                enable if needed.
        """
        kwargs["date"] = FLAGS.date
        kwargs["experiment_id"] = FLAGS.experiment_id
        kwargs["game_name"] = FLAGS.game_name
        self.init_record(**kwargs)
        self.init(**kwargs)
        self._simulation=True

        self.set_state(state, create_mode=True)

        self.step(action=action)  # simulate, perform action
        # action_hold_cooldown = 1

        ## Agent cannot imagine that it takes actions more frequently than
        ## it is allowed to in the actual environment.
        for i in xrange(1, action_limit):
            # Exit simulation if game is not running
            # if not self.running:
            if self.lost or self.won:
                break

            # if action_hold_cooldown > 0:
            #     self.step()
            #     action_hold_cooldown -= 1
            if hold_action:
                self.step(action=action)
                # action_hold_cooldown = 1
            elif i <= hold_limit and not hold_action:
                self.step(action=action)
                # action_hold_cooldown = 1
            else:
                self.step()
                # action_hold_cooldown = 1

        # get simulated state and events that have occurred over the last 'action_limit' timesteps (i.e., between player actions)
        return_state = self.get_state(action_limit)
        self._simulation=False

        return return_state

    def extract_events_from_timesteps(self, last_n_timesteps=15):
        ## returns all events that took place between initial and final timestep
        ## See docstring for an important note on ground_truth_conditions/effects
        final_timestep = self.timestep
        initial_timestep = final_timestep - last_n_timesteps

        ground_truth_conditions = {k:v for k,v in self.ground_truth_conditions.items() if initial_timestep<k<=final_timestep}

        ground_truth_effects = {k:v for k,v in self.ground_truth_effects.items() if initial_timestep<k<=final_timestep}

        return ground_truth_conditions, ground_truth_effects

    def frame_simulate(self, state, action, action_limit, hold_action, hold_limit, **kwargs):
        """TODO: Modify and update with hold action feature.
        Simulate all frames for a state and action.

        This function stores all the frames between an action.

        Args:
            state: start state.
            action: performed action.
            preserve_state: ensures that whatever the state of theory.scene prior to the simulate call
                remains the state afterwards. There's a speed penalty, though, so only
                enable if needed.

        Return:
            A list of states that correspond to all the frames in performing an action.
        """

        frames = []
        kwargs["date"] = FLAGS.date
        kwargs["experiment_id"] = FLAGS.experiment_id
        kwargs["game_name"] = FLAGS.game_name
        self.init_record(**kwargs)
        self.init(**kwargs)

        self.set_state(state, create_mode=True)

        self.step(action=action)  # simulate, perform action
        frames.append(self.get_state())
        action_hold_cooldown = 1

        ## Agent cannot imagine that it takes actions more frequently than
        ## it is allowed to in the actual environment.
        for i in xrange(1, action_limit):
            # Exit simulation if game is not running
            # if not self.running:
            if self.lost or self.won:
                break

            # if action_hold_cooldown > 0:
            #     self.step()
            #     action_hold_cooldown -= 1
            if hold_action:
                self.step(action=action)
                # action_hold_cooldown = 1
            elif i <= hold_limit and not hold_action:
                self.step(action=action)
                # action_hold_cooldown = 1
            else:
                self.step()
                # action_hold_cooldown = 1

            frames.append(self.get_state(action_limit))

        return frames

    def __repr__(self):
        return "<BasicScene>"
