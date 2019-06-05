import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time
from neuroflight_trainer.gyms.rewards import RewardEnv

class ContinuousEnv(RewardEnv): 
    def __init__(self,  
                 max_rate = 800, 
                 pulse_width = 2,
                 max_sim_time = 30,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = max_sim_time
        )
        self.max_rate = max_rate
        self.pulse_width = pulse_width
        self.first_step = True
        self.next_pulse_time = pulse_width

    def command_generator(self):
        if self.sim_time > self.next_pulse_time:
            self.command_start_time = self.sim_time
            self.omega_target = self.sample_target()
            self.next_pulse_time += self.pulse_width
            self.target_reached = np.array([False, False, False])
            self.ts = [] #Track times
            self.es = [] #Track errors

    def step(self, action):
        # begin with a non-zero step
        if self.first_step:
            self.first_step = False
            self.omega_target = self.sample_target()
        return super().step(action)

    def reset(self):
        self.first_step = True
        self.next_pulse_time = self.pulse_width
        self.omega_target = self.sample_target()
        return super().reset()

    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        # Make sure the new command is different
        """
        self.last_omega_target = self.omega_target[:]
        rand = self.omega_target[:]
        while (self.last_omega_target == rand).all():
        """
        return self.np_random.randint(-self.max_rate, self.max_rate, size=3)



class ContinuousErrDeltaErrEnv(ContinuousEnv):
    def __init__(self,  
                 max_rate = 800, 
                 pulse_width = 2,
                 max_sim_time = 30,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 

        super().__init__(
                 max_rate = max_rate,
                pulse_width = pulse_width,
                 max_sim_time = max_sim_time,
                 aircraft_config=aircraft_config,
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

class ContinuousErrDeltaErrEnv2(ContinuousEnv):
    def __init__(self,  
                 max_rate = 800, 
                 pulse_width = 2,
                 max_sim_time = 30,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 

        super().__init__(
                 max_rate = max_rate,
                pulse_width = pulse_width,
                 max_sim_time = max_sim_time,
                 aircraft_config=aircraft_config,
                 action_bounds = action_bounds,
                num_inputs = num_inputs
        )

    def state(self):
        """ Get the current state 
        """
        err_rad = np.array(list(map(math.radians, self.measured_error)))
        last_err_rad = np.array(list(map(math.radians, self.last_measured_error)))

        error_delta = (err_rad - last_err_rad)
        return np.concatenate([err_rad, error_delta]) 

    def compute_reward(self):
        err_rad = np.array(list(map(math.radians, self.true_error)))
        return -np.linalg.norm(err_rad)

class ContinuousErrMotorEnv(ContinuousEnv):
    def __init__(self,  
                 max_rate = 800, 
                 pulse_width = 2,
                 max_sim_time = 30,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 7
                 ): 

        super().__init__(
                 max_rate = max_rate,
                pulse_width = pulse_width,
                 max_sim_time = max_sim_time,
                 aircraft_config=aircraft_config,
                 action_bounds = action_bounds,
                num_inputs = num_inputs
        )

    def state(self):
        """ Get the current state 
        """
        err_rad = np.array(list(map(math.radians, self.measured_error))) / math.radians(self.max_rate)
        last_err_rad = np.array(list(map(math.radians, self.last_measured_error)))

        error_delta = (err_rad - last_err_rad)
        max_rad_s = 2194
        vel = self.esc_motor_angular_velocity * 0.104719755 
        vel_scaled = np.minimum(vel/max_rad_s, np.ones(4))
        return np.concatenate([err_rad, vel_scaled]) 

