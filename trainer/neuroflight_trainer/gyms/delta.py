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
        self.last_delta = np.zeros(4)
        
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


        step_time =  (self.sim_time-self.command_start_time) 
        decay = 1 - self.iteration/self.max_training_steps
        max_percent_threhold = 0.1
        static_threshold = max(10 * decay, 1)
        threshold = max(np.linalg.norm(self.omega_target) * max_percent_threhold * decay, np.linalg.norm([static_threshold]*3))

        delta_min_reward = 0
        min_y_reward = 0
        if np.linalg.norm(self.true_error) <= threshold and step_time > 0.5:
            delta_min_reward = 100 * ((0.1**0.2) - np.average(np.abs(delta))**0.2)
            #print ("+", delta_min_reward)
            min_y_reward = 10 * (1 - np.average(self.y))

        #self.imu_angular_velocity_rpy - self.last_imu_angular_velocity_rpy

        # A delta can occur at +- 6
        rpy_delta = -10 * np.sum(np.abs(self.imu_angular_velocity_rpy - self.last_imu_angular_velocity_rpy)) * step_time

        d_delta = -1e4 * np.sum(np.abs(delta - self.last_delta))

        reward = np.sum([
            d_delta,
            rpy_delta, 
            #min_y_reward,
            #delta_min_reward,
            -1e4 * np.average(np.abs(delta)),
            -10 * np.average(self.y),
            self.doing_nothing_penalty(),
            #-np.linalg.norm(self.true_error),
            -np.sum(np.abs(self.true_error)**2) * step_time,
            #-0.5 * np.average(np.abs(delta)), # decrease the switching
            -1e9 *  np.sum(np.maximum((self.y + delta) - np.ones(4), np.zeros(4)) ),
            #-1 * np.sum(self.oversaturation())
        ])

        # give a bit of a reward if not maxing out
        #reward += (20 * np.sum(self.max_delta - delta))
        # if what is added will saturate output
        #over = -1e9 *  np.sum(np.maximum((self.y + delta) - np.ones(4), np.zeros(4)) )
        
        #under= -1e9 *  np.sum(np.abs(np.minimum((self.y + delta), np.zeros(4)) ))
        #print ("Over=", over, " Under=", under)

        self.command_generator()
        # call after state is called
        state = self.state_fn(self)

        self.last_measured_error = self.measured_error
        self.last_true_error = self.true_error
        self.iteration += 1

        self.last_y = self.y.copy()
        self.last_delta = delta.copy()

        self.dbg = {
            "ac": action,
            "delta": delta
        }
        return state, reward, done, self.dbg


    def reset(self):
        self.state_history = []
        return super().reset()
