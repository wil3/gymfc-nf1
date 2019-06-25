import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time
from neuroflight_trainer.gyms.step import StepEnv
from neuroflight_trainer.gyms.continuous import ContinuousEnv
class DeltaEnv(ContinuousEnv):
    def __init__(self,  
                 max_rate = 1200, 
                 width = 2,
                 max_sim_time = 4,
                 aircraft_config=None,
                 action_bounds = [0, 1],
                 state_fn = None,
                 max_delta = 0.1,
                 state_memory_size = 1,
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            #width = width,
            #max_sim_time = max_sim_time,
            state_fn = state_fn,
            max_rate = max_rate
        )
        self.state_memory_size = state_memory_size
        self.max_delta = max_delta
        self.state_history = []
        
    def step(self, action):
        self.action = action 
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)

        delta = self.action_to_control_signal(action, self.action_bounds[0], self.action_bounds[1], y_low=-self.max_delta, y_high=self.max_delta)
        self.y = np.clip(self.y + delta, 0, 1) 
        #print ("Y=", self.y, " Delta=", delta)
        self.command_ys.append(self.y)
        self.obs = self.step_sim(self.y)

        self.true_error = self.omega_target - self.imu_angular_velocity_rpy
        if self.noise_sigma != 0:
            self.measured_error = self.true_error + self.np_random.normal(0, self.noise_sigma, size=3)
        else:
            self.measured_error = self.true_error

        done = self.sim_time >= self.max_sim_time

        reward = -np.sum(np.abs(self.true_error)**2)

        # give a bit of a reward if not maxing out
        reward += (20 * np.sum(self.max_delta - delta))
        #inactive_motor_count = np.sum(np.max(self.command_ys, axis=0) <= 0.01) 
        #if inactive_motor_count == 4:
        #    reward -= 1e9

        if np.sum((self.y == 0)) > 2 and not (self.omega_target == np.zeros(3)).all():
            reward -= 3 * (10e3**2)

        # if what is added will saturate output
        over = -1e9 *  np.sum(np.maximum((self.y + delta) - np.ones(4), np.zeros(4)) )
        
        #under= -1e9 *  np.sum(np.abs(np.minimum((self.y + delta), np.zeros(4)) ))
        #print ("Over=", over, " Under=", under)

        reward += over
        reward -= (1000 * np.sum(self.oversaturation()))
        #reward += under
        self.command_generator()
        # call after state is called
        state = self.state_fn(self)

        self.last_measured_error = self.measured_error
        self.last_true_error = self.true_error
        self.iteration += 1

        self.last_y = self.y.copy()

        self.dbg = {
            "ac": action,
            "delta": delta
        }
        return state, reward, done, self.dbg


    def reset(self):
        self.state_history = []
        return super().reset()
