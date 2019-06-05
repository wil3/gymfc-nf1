import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time
from neuroflight_trainer.gyms.rewards import RewardEnv

class StepEnv(RewardEnv): 
    def __init__(self,  
                 max_rate = 800, 
                 width = 1,
                 max_sim_time = 2,
                 aircraft_config=None,
                 action_bounds = [0, 1],
                 num_inputs = 6
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = max_sim_time
        )

        self.max_rate = max_rate
        self.step_width = width
        self.rising = True
        self.command_start_time = 0
        self.ts = [] #Track times
        self.es = [] #Track errors


    def step(self, action):
        # begin with a non-zero step
        if len(self.omega_target) == 0:
            self.last_omega_target = self.omega_target
            self.omega_target = self.sample_target()
        ret = super().step(action)
        return ret

    def command_generator(self):
        if self.sim_time > self.step_width and self.rising: 
            self.omega_target = np.zeros(3)
            self.command_start_time = self.step_width
            self.rising = False
            self.ts = [] #Track times
            self.es = [] #Track errors

    def reset(self):
        self.rising = True
        self.command_start_time = 0
        self.ts = [] #Track times
        self.es = [] #Track errors
        return super().reset()

    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        # Beta is [0-1] convert to [-1, 1] then scale by max rate 
        return self.np_random.randint(-self.max_rate, self.max_rate, size=3)


class StepErrDeltaErrEnv(StepEnv):
    def __init__(self,  
                 max_rate = 800,
                 width = 1,
                 max_sim_time = 2,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 

        super().__init__(
                 width = width,
                 max_sim_time = max_sim_time,
                 aircraft_config=aircraft_config,
                    max_rate = max_rate,
                 action_bounds = action_bounds,
                num_inputs = num_inputs
        )

    def state(self):
        """ Get the current state 
        """
        err_rad = np.array(list(map(math.radians, self.measured_error)))# / math.radians(self.max_rate)
        last_err_rad = np.array(list(map(math.radians, self.last_measured_error)))
        error_delta = (err_rad - last_err_rad)
        return np.concatenate([err_rad, error_delta]) 

class StepErrDeltaErMotorEnv(StepEnv): 
    def __init__(self,  
                 max_rate = 800,
                 width = 1,
                 max_sim_time = 2,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 10
                 ): 

        super().__init__(
                 width = width,
                 max_sim_time = max_sim_time,
                 aircraft_config=aircraft_config,
                max_rate = max_rate,
                 action_bounds = action_bounds,
                num_inputs = num_inputs
        )

    def state(self):
        """ Get the current state 
        
        ob = [angular velocity, accel, orientation, rpm]
        """
        error_delta = (self.measured_error - self.last_measured_error)
        return np.concatenate([self.measured_error, error_delta, self.esc_motor_angular_velocity ]) 


