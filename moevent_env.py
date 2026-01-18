import gym
from gym import spaces
from gym.utils import seeding
import numpy as np


class TTOPEnv(gym.Env):
    def __init__(self):
        self.mass = 300 * (10**3)
        self.gravity_acceleration = 9.8
        self.radious = 0.8
        self.time_step = 2
        self.delta_time = 1e-2
        self.planning_time = 90
        self.distance_between_stations = 2000
        self.F_lower = 864 * (10**3)
        self.init_F_upper = 576 * (10**3)
        self.F_upper = self.init_F_upper
        self.threshold_velocity1 = 40
        self.threshold_velocity2 = 70
        self.velocity_limit = 110
        self.allowable_error_of_position = 50.0
        self.norm_vector = np.array([self.planning_time, self.distance_between_stations, self.velocity_limit/3.6], dtype=np.float32)
        self.num_envs = 1
        self.s0_distrib = []

        self.n = 10
        self.alpha = 1.32
        self.beta = 0.0164
        self.gamma = (0.0280 + 0.0078*(self.n-1)) / ((self.mass/(10**3))*self.gravity_acceleration)

        self.low = np.array([0, 0, 0], dtype=np.float32)
        self.high = np.array([
            self.planning_time,
            self.distance_between_stations + self.velocity_limit*self.time_step,
            self.velocity_limit,
        ], dtype=np.float32)

        Num_of_Action = 4
        self.action_space = spaces.Discrete(Num_of_Action)
        self.observation_space = spaces.Box(self.low, self.high, dtype=np.float32)
        self.previous_velocity = self.dictionary()
        self.s0 = (0, 0, 0)
        self.reset()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def maximum_force(self, velocity):
        if velocity*3.6 <= self.threshold_velocity1:
            max_torque = 576
        elif self.threshold_velocity1 < velocity*3.6 <= self.threshold_velocity2:
            max_torque = 34560 / (velocity*3.6 + 20)
        else:
            max_torque = 448331 / ((velocity*3.6 - 29.2638)**2) + 113.842
        max_force = (max_torque*(10**3)) / self.radious
        return max_force

    def runnning_resistance(self, velocity):
        Rr_weight = self.alpha + self.beta*(velocity*3.6) + self.gamma*((velocity*3.6)**2)
        Rr = Rr_weight * (self.mass / (10**3)) * self.gravity_acceleration
        return Rr

    def convert_action(self, action):
        return action%4, (action//4+1)*2

    def can_action(self, previous_action):
        if previous_action is None:
            return [3, 2, 1, 0]
        elif previous_action == 3:
            return [3, 2, 1, 0]
        elif previous_action == 2:
            return [2, 1, 0]
        elif previous_action == 1:
            return [1, 0]
        else:
            return [0]

    def reward_function(self, next_state, current_time, action2, energy, action_sequence, weight):
        energy_reward, time_reward, constraint_reward, finposi_reward, suc_reward = 0, 0, 0, 0, 0
        energy_reward_unweighted, time_reward_unweighted = 0, 0
        time, position, velocity = next_state

        energy_reward = - 0.001 * energy * weight[0]
        energy_reward_unweighted = - 0.001 * energy

        done = bool(time == current_time + action2 and (time >= self.planning_time * 2 or velocity == 0))

        if done and velocity == 0:
            finposi_reward = (position / 2000) ** 2 if position <= 2000 + self.allowable_error_of_position else 0

        if done:
            if position > 2000 + self.allowable_error_of_position:
                constraint_reward -= 1
            if velocity != 0:
                constraint_reward -= 1

            if abs(position - self.distance_between_stations) <= self.allowable_error_of_position and velocity == 0:
                time_reward = - time / 180 * weight[1]
                time_reward_unweighted = - time / 180
                suc_reward = 2

        reward = energy_reward + time_reward + constraint_reward + finposi_reward + suc_reward
        return reward, energy_reward, time_reward, energy_reward_unweighted, time_reward_unweighted, done

    def accel(self, action, velocity):
        running_resistance = self.runnning_resistance(velocity)
        if action == 0:
            force = -self.F_lower
        elif action == 1:
            if velocity == 0:
                running_resistance = 0
            force = 0
        elif action == 2:
            if velocity == 0:
                running_resistance = 0
            force = running_resistance
        else:
            force = self.maximum_force(velocity)
        acceleration = (1/self.mass) * (force - running_resistance)
        return acceleration, force, running_resistance

    def dictionary(self):
        dic = {}
        for vv in range(int(self.velocity_limit / 0.01)):
            v = vv * 0.01 / 3.6
            for action in range(self.action_space.n):
                accel = self.accel(action, v)[0]
                v_dash = v + accel * self.time_step
                v_dash = round(v_dash, 1)
                if 0 <= v_dash < self.velocity_limit:
                    if v_dash not in dic:
                        dic[v_dash] = {}
                    dic[v_dash][action] = v
        return dic

    def _move(self, action1, action2):
        time, position, velocity = self.state
        acceleration, force, running_resistance = self.accel(action1, velocity)
        previous_velocity = velocity

        time += self.time_step
        velocity += acceleration * self.time_step
        if velocity < 0:
            velocity = 0
            position += -(previous_velocity**2)/acceleration + 0.5*(previous_velocity**2)/acceleration
            energy = 0
        else:
            position += previous_velocity*self.time_step + 0.5*acceleration*(self.time_step**2)
            energy = 0.5 * (force*previous_velocity + force*velocity) * self.time_step if force > 0 else 0

        next_state = (time, position, velocity)
        energy = energy / (10**6)
        return next_state, energy, acceleration

    def step(self, current_time, action1, action2, action_sequence, weight):
        self.state, energy, acceleration = self._move(action1, action2)
        reward, energy_reward, time_reward, energy_reward_unweighted, time_reward_unweighted, done = self.reward_function(
            self.state, current_time, action2, energy, action_sequence, weight
        )
        norm_state = self.normalize_state()
        return norm_state, reward, energy_reward, time_reward, energy_reward_unweighted, time_reward_unweighted, done, {"energy": energy, "action": (action1, action2), "accel": acceleration}

    def normalize_state(self):
        state = np.array(self.state, dtype=np.float32)
        return state / self.norm_vector

    def inverse_norm_state(self, norm_state):
        state = norm_state * self.norm_vector
        state[0] = int(state[0])
        return state

    def set_s0(self, s0):
        self.s0 = s0

    def reset(self):
        self.state = self.s0
        return self.normalize_state()

    def close(self):
        pass
