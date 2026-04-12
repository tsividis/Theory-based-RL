"""
Planner
-----
Class that parses objects into concepts (Ball and Bullet).

TODO(JP): The information in agent_class has a different structure from the information
    stored for ball and bullet classes.
"""

#####################
#                   #
#      IMPORTs      #
#                   #
#####################

# Standard library
from collections import Counter

# Third party
from absl import logging
from IPython import embed
import numpy as np

#######################
#                     #
# ObjectConceptParser #
#                     #
#######################

class ObjectConceptParser(object):

    def __init__(self, OBJECT_PARSER_PARAMS, hardcode=False):
        self.gap = OBJECT_PARSER_PARAMS["gap"]
        self.position_near_agent_threshold = OBJECT_PARSER_PARAMS["position_near_agent_threshold"]
        self.bullet_bbox_width_threshold = OBJECT_PARSER_PARAMS["bullet_bbox_width_threshold"]
        self.ball_bbox_width_threshold = OBJECT_PARSER_PARAMS["ball_bbox_width_threshold"]
        self.HARDCODE = hardcode
        self.ball_candidates = []
        self.bullet_candidates = []

    def detect_classes(self, best_keyboard_controller_ever, interpolated_sah, object_classes, theories):
        """finds classes for ball and bullet objects, if any

        TODO: This iterates over the complete sah. This must be slow. Have somethin like candidates per timestep.
        """
        # clear up object class dict
        self.theories = theories
        self.object_classes = object_classes
        bullet_possible = True
        ball_possible = True
        # WINDOW_SIZE = 1

        # agent class is whatever's keyboard controlled
        agent_class = None
        if best_keyboard_controller_ever != {}:
            agent_class = best_keyboard_controller_ever['class_name']
        else:
            # no agent, so can't find bullet
            bullet_possible = False

        # search for ball or bullet classes
        ball_candidates = []
        bullet_candidates = []

        if bullet_possible:
            for t, (s, a) in enumerate(interpolated_sah):

                # find agent object at current state (for bullet)
                agent_obj = [obj for id_, obj in s['instances'].items() if str(obj['class_name']) == agent_class]
                if agent_obj != []:
                    agent_obj = agent_obj[0]
                else:
                    continue

                # Keep objects that recently spawned (no more than 5 steps)
                for id_, obj in s['instances'].items():
                    if "age" in obj.keys() and obj["age"] > 5:
                        continue

                    # is bullet
                    is_bullet_candidate, pos_from_agent, bullet_direction = self.is_bullet(obj, agent_obj, s)
                    if is_bullet_candidate:
                        bullet_candidates.append((obj['class_name'], pos_from_agent, bullet_direction))

        if ball_possible:
            for t, (s, a) in enumerate(interpolated_sah):
                for id_, obj in s['instances'].items():
                    if self.is_ball(obj, s):
                        vx, vy = obj['forward_velocity']
                        ball_candidates.append((
                            obj['class_name'], obj['forward_velocity'], "0"))

        # log candidates
        logging.debug("ball_candidates: {}".format(ball_candidates))
        logging.debug("bullet_candidates: {}".format(bullet_candidates))

        # decide from candidates if there is really a ball or bullet
        # check if all candidates have the same class (TO BE REMOVED)
        if len(set([c[0] for c in ball_candidates])) < 1:
            ball_possible = False

        if len(set([c[0] for c in bullet_candidates])) < 1:
            bullet_possible = False

        # --------------------------------------------------
        # HACK(JP): HARD CODE object classes
        # --------------------------------------------------
        if self.HARDCODE:

            # set object class dict
            if agent_class != None:
                self.object_classes = {'agent_class': agent_class}

            if FLAGS.game_name == "Carnival":
                self.object_classes['bullet_class'] = ('11', [-1.1212121212121247, 51.96969696969697], 'UP')
                return

            elif FLAGS.game_name == "SpaceInvaders":
                self.object_classes['bullet_class'] = ('12', [7.0, 51.67391304347825], 'UP')
                return

            elif FLAGS.game_name == "Breakout":
                ball_class = "12"
                self.object_classes['ball_class'] = (ball_class, (1.0, -1.0), '0')
                if ball_class not in self.planner.heuristic_params["objects_whose_trajectories_we_affect"]:
                    self.planner.heuristic_params["objects_whose_trajectories_we_affect"].append(ball_class)
                return

            elif FLAGS.game_name == "Pong":
                ball_class = "7"
                self.object_classes['ball_class'] = (ball_class, (1.0, 2.0), '0')
                if ball_class not in self.planner.heuristic_params["objects_whose_trajectories_we_affect"]:
                    self.planner.heuristic_params["objects_whose_trajectories_we_affect"].append(ball_class)
                return
        # --------------------------------------------------
        # set object class dict
        if agent_class != None:
            self.object_classes['agent_class'] = agent_class
            logging.info("Agent class: {}".format(agent_class))

        # check for no possibles and all possibles
        if not (ball_possible or bullet_possible):
            logging.info("Exit: ball possible - {} and bullet possible - {}".format(ball_possible, bullet_possible))
            return

        if ball_possible and bullet_possible:
            # take whichever has more candidates
            if len(bullet_candidates) >= len(ball_candidates):
                ball_possible = False
            else:
                bullet_possible = False

        # pick most recent instance of most commonly occuring candidate class
        if ball_possible:
            ball = self.most_common_candidate(ball_candidates)
        elif bullet_possible:
            bullet = self.most_common_candidate(bullet_candidates, True)

        if ball_possible:
            self.object_classes['ball_class'] = ball
            logging.info("Ball class: {}".format(ball))
        if bullet_possible:
            self.object_classes['bullet_class'] = bullet
            logging.info("Bullet class: {}".format(bullet))


    def check_controller(self, class_name, controller_names):
        if not isinstance(controller_names, list):
            controller_names = [controller_names]

        node = self.dfs(class_name, self.theories['best'])

        if "controller" not in node['props']:
            learned_controller = None
        else:
            learned_controller = node['props']['controller']['name']

        return learned_controller in controller_names


    def is_bullet(self, obj, agent_obj, state):
        """check if
            a) walker controlled
            b) position near agent
            c) velocity away from agent
        """
        # TODO(JP): We should try to avoid having this try in place. The reason for
        # this try was that when the object initial velocity is empty it throws an error.
        # I'm not sure this is still the case.
        # HACK(GENERAL: Hard coding)

        try:
            # logging.info('--------------')
            # logging.info("Bullet candidate")
            # logging.info("obj: {}, agent: {}".format(obj['class_name'], agent_obj['class_name']))

            # position near agent
            op = np.array(obj['position'])
            ap = np.array(agent_obj['position'])
            obj_is_right_agent = op[0] - ap[0] > 0
            obj_is_above_agent = op[1] - ap[1] > 0
            x_dominating_axis = abs(obj["forward_velocity"][0]) > abs(obj["forward_velocity"][1])
            y_dominating_axis = abs(obj["forward_velocity"][1]) > abs(obj["forward_velocity"][0])
            vertical_movement = obj['walking_direction'] in ["DOWN", "UP"]
            horizontal_movement = obj['walking_direction'] in ["LEFT", "RIGHT"]
            object_direction = obj['walking_direction']
            # bullet_direction = extrapolate_bullet_direction(obj, agent_obj) #

            # walker or none controlled
            if not self.check_controller(obj['class_name'], ["Walker", None]):
                # logging.info('REJECTED: Class is not controller by a Walker or None controller')
                return False, 0.0, None

            if not x_dominating_axis and not y_dominating_axis:
                # logging.info("REJECTED: there is no dominating axis.")
                return False, 0.0, None

            if y_dominating_axis and horizontal_movement:
                # logging.info("REJECTED: y_dominating_axis {} horizontal_movement {}".format(y_dominating_axis, horizontal_movement))
                return False, 0.0, None

            if x_dominating_axis and vertical_movement:
                # logging.info("REJECTED: x_dominating_axis {} vertical_movement {}".format(x_dominating_axis, vertical_movement))
                return False, 0.0, None

            if np.linalg.norm(op - ap) > self.position_near_agent_threshold:
                # logging.info("REJECTED: Object's position not near agent")
                return False, 0.0, None

            if not object_moves_away_from_agent(op, obj['walking_direction'], ap, verbose=True):
                # logging.info("REJECTED: Not moving away from agent (UP)")
                return False, 0.0, None

            if not object_is_slim(obj["bounding_rect_dimensions"][0], self.bullet_bbox_width_threshold):
                # logging.info('REJECTED: width of bb is greater than {}:{}'.format(
                #         self.bullet_bbox_width_threshold, obj["bounding_rect_dimensions"][0]
                #     )
                # )
                return False, 0.0, None

            # TODO(JP): spawn location is not available for all objects.
            # Make it available if we need it.
            #
            # if not object_origin_was_close_to_agent(obj["object_spawn_location"], ap, self.position_near_agent_threshold):
            #     # logging.info("REJECTED: Object's position not near agent")
            #     return False, 0.0, None

            # width of bounding box is less than threshold value
            tmp = obj['bounding_rect_dimensions'][0] > self.bullet_bbox_width_threshold
            # logging.info(
            #     "BB: {} > {} : {}".format(obj['bounding_rect_dimensions'], self.bullet_bbox_width_threshold, tmp)
            # )

            if obj['bounding_rect_dimensions'][0] > self.bullet_bbox_width_threshold:
                # logging.info('REJECTED: width of bb is greater than {}:{}'.format(
                #         self.bullet_bbox_width_threshold, obj['bounding_rect_dimensions'][0]
                #     )
                # )
                return False, 0.0, None

            # Determine spawn position
            ov = np.array(obj['mean_velocity']/100) * obj["age"]
            op = np.array(obj['position'])
            ap = np.array(agent_obj['position'])
            bullet_spawning_position = ((op - ap) - ov).tolist()

            return True, bullet_spawning_position, obj['walking_direction']

        except Exception as e:
            logging.debug("ERROR: something went wrong with object.")
            print e
            return False, 0.0, None

    def is_ball(self, obj, s):
        """check if
            a) None controlled
            b) velocity not zero on any axis
            c) velocity is downward
        -----
        NOTE(JP): I can see how this conditions can think that bullets in SI are balls.
        """
        # logging.info('--------------')
        # logging.info("Ball candidate")
        # logging.info("obj: {}".format(obj['class_name']))
        # none controlled
        if not self.check_controller(obj['class_name'], None):
            # logging.info('REJECTED: not none controlled')
            return False

        # velocity not zero on any axis
        if obj['forward_velocity'][0] == 0 or obj['forward_velocity'][1] == 0:
            # logging.info('REJECTED: velocity is zero on some axis. velocity: {}'.format(obj['forward_velocity']))
            return False

        # width of bounding box is less than threshold value
        if obj['bounding_rect_dimensions'][0] > self.ball_bbox_width_threshold:
            # logging.info('REJECTED: width of bb is greater than {}:{}'.format(
            #         self.ball_bbox_width_threshold, obj['bounding_rect_dimensions'][0]
            #     )
            # )
            return False

        # length/width ratio is more than threshold value
        d1, d2 = obj['bounding_rect_dimensions']
        # logging.debug("d1={}, d2={}".format(d1, d2))
        if d1/d2 > 2.5 or d2/d1 > 2.5:
            # logging.debug("DIMENSION RATIO IS TOO HIGH (> 2.5). REJECTING.")
            return False

        # velocity is downward
        # if obj['forward_velocity'][1] > 0:
        #     logging.info('velocity is upward', obj['forward_velocity'])
        #     return False

        return True


    def dfs(self, class_name, theory):
        """find theory object for given class
        """
        def helper(nodes):
            for node in nodes:
                if node["name"] == class_name:
                    return node

                if "children" in node and len(node["children"]):
                    rv = helper(node["children"])
                    if rv:
                        return rv

        return helper(theory.game_desc["descriptions"]["classes"])


    def most_common_candidate(self, candidates, bullet=False):
        counts = Counter()
        for c in candidates[-1::-1]:
            counts[(c[0], c[2])] += 1
        best_candidate_params = counts.most_common()[0][0]

        x_positions, y_positions = [], []

        for c in candidates:
            if (c[0], c[2]) == best_candidate_params:
                if bullet:
                    x_positions.append(c[1][0])
                    y_positions.append(c[1][1])
                    ans = c
                else:
                    return c

        if ans is None:
            raise Exception("Couldn't find best candidate.")
        else:
            n = float(len(x_positions))
            ans = [ans[0], [sum(x_positions) / n, sum(y_positions) / n], ans[2]]
            return ans


def extrapolate_bullet_direction(obj, agent_obj):
    """DEPRECATED
    """
    op = np.array(obj['position'])
    ap = np.array(agent_obj['position'])
    obj_is_right_agent = op[0] - ap[0] > 0
    obj_is_above_agent = op[1] - ap[1] > 0
    vertical_movement = obj['walking_direction'] in ["DOWN", "UP"]
    horizontal_movement = obj['walking_direction'] in ["LEFT", "RIGHT"]

    # Default bullet direction UP.
    # NOTE(JP): Not sure how common is this case.
    bullet_direction = "UP"

    # Determine what direction the bullet is moving. Here we find the where the
    # bullet's position is relative to the agent and then we just assume that the
    # things we shoot move away from the agent.
    if vertical_movement:
        if obj_is_above_agent:
            bullet_direction = "UP"
        else:
            bullet_direction = "DOWN"
    elif horizontal_movement:
        if obj_is_right_agent:
            bullet_direction = "RIGHT"
        else:
            bullet_direction = "LEFT"

    return bullet_direction


def is_bullet(obj, agent):
    """
    We are hardcoding the criteria to decide whether an object is a bullet.
        - Width of object == 1 px
        - Moving away from the agent. We need to know where the agent resides.
        - (Not sure) It moves only along one axis.

        Will not implement for now
        - Position near agent: distance < 150 px.
        - The object is moving.
        - Walking directions is consistent with dominating axis.
            - dominating y-axis and vertical movement
            - dominating x-axis and horizontal movement
        - Controller is a Walker or None.

    Args:
        obj ([type]): [description]

    Returns:
        [type]: [description]
    """
    if agent == None:
        return False
    # logging.info("[CONCEPT] is_bullet")
    # print "$" * 50
    # print "Object"
    # print obj
    # print "Agent"
    # logging.info(agent)
    is_bullet = True
    is_bullet &= object_is_slim(obj.bounding_box[2])
    is_bullet &= object_moves_away_from_agent(obj.adjusted_centroid, obj.walking_direction, agent.adjusted_centroid)
    # is_bullet &= object_origin_was_close_to_agent(obj.spawn_location, agent.centroid)
    # is_bullet &= object_moves_in_straight_line(obj)
    print "$" * 50
    return is_bullet

def object_is_slim(object_width, max_width=1):
    # if not object_width <= max_width:
    #     logging.info("object_is_slim: {}".format(object_width <= max_width))
    return object_width <= max_width

def object_moves_away_from_agent(object_position, object_direction, agent_position, verbose=False):
    op = np.array(object_position)
    ap = np.array(agent_position)
    obj_is_above_agent = op[1] - ap[1] > 0
    obj_going_up = object_direction == "UP"
    # if verbose and not (obj_is_above_agent and obj_going_up):
    #     logging.info("obj_is_above_agent: {}".format(obj_is_above_agent))
    #     logging.info("obj_going_up: {} - {}".format(obj_going_up, object_direction))
    #     logging.info("Moves away from agent: {}".format(obj_is_above_agent and obj_going_up))
    return obj_is_above_agent and obj_going_up
    # return True

def object_origin_was_close_to_agent(object_spawn_location, agent_position, max_distance=100):
    # OBJECT_PARSER_PARAMS["position_near_agent_threshold"]
    op = np.array(object_spawn_location)
    ap = np.array(agent_position)
    # if not np.linalg.norm(op - ap) <= max_distance:
    #     logging.info("object_origin_was_close_to_agent: {}".format(np.linalg.norm(op - ap) <= max_distance))
    return np.linalg.norm(op - ap) <= max_distance
    # return True

def object_moves_in_straight_line(obj):
    # y_dominating_axis = abs(objforward_velocity"][1]) > abs(obj["forward_velocity"][0])
    # moves_in_straight_line = obj["forward_velocity"][0] == 0.0 # TODO(JP): should we switch to int?
    # return y_dominating_axis and moves_in_straight_line
    return True
