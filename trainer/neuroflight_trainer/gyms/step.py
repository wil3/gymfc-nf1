import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time
from neuroflight_trainer.gyms.gymfc_ref import ReferenceModel

class StepEnv(ReferenceModel): 

    def __init__(self,  
                 omega_bounds = [-800, 800], 
                 max_command_change = 0,
                 max_sim_time = 30., 
                 command_time_range=[0.5, 2.0],
                 aircraft_config=None,
                 min_acceleration=1000, # What is the acceleration in deg/s^2?
                 action_bounds = [-1, 1]
                 ): 
        super().__init__(omega_bounds = omega_bounds,
                         max_sim_time = max_sim_time,
                         command_time_range = command_time_range,
                         aircraft_config = aircraft_config,
                         action_bounds = action_bounds)

        self.change_commmand_time = 2

    def check_issue_command(self):
        if self.sim_time > self.change_commmand_time: 
            self.omega_target = np.zeros(3) 

    def compute_reward(self):
        return -np.sum(np.power(self.true_error, 2))

class StepMotorEnv(ReferenceModel): 

    def __init__(self,  
                 omega_bounds = [-800, 800], 
                 max_command_change = 0,
                 max_sim_time = 30., 
                 command_time_range=[0.5, 2.0],
                 aircraft_config=None,
                 min_acceleration=1000, # What is the acceleration in deg/s^2?
                 action_bounds = [-1, 1]
                 ): 
        super().__init__(omega_bounds = omega_bounds,
                         max_sim_time = max_sim_time,
                         command_time_range = command_time_range,
                         aircraft_config = aircraft_config,
                         action_bounds = action_bounds,
                         num_inputs = 7
                         
                         )

        self.command_start_time = 0
        self.change_commmand_time = 2
        self.changed = False

    def check_issue_command(self):
        if self.sim_time > self.change_commmand_time and not self.changed: 
            self.omega_target = self.sample_target() 
            self.changed = True
            self.command_start_time = 2

    def compute_reward(self):
        if self.sim_time - self.command_start_time > 0.3:
            return -np.sum(np.power(self.true_error, 2))
        else: 
            return 0

    def state(self):
        """ Get the current state 
        
        ob = [angular velocity, accel, orientation, rpm]
        """
        state = self.obs.copy()
        error_delta = (self.measured_error - self.last_measured_error)
        return np.concatenate([self.measured_error, self.esc_motor_angular_velocity ]) 


    def reset(self):
        self.changed = False
        self.command_start_time = 0
        return super().reset()

class StepMotorClippedEnv(StepMotorEnv): 

    def __init__(self,  
                 omega_bounds = [-800, 800], 
                 max_command_change = 0,
                 max_sim_time = 30., 
                 command_time_range=[0.5, 2.0],
                 aircraft_config=None,
                 min_acceleration=1000, # What is the acceleration in deg/s^2?
                 action_bounds = [-1, 1]
                 ): 
        super().__init__(omega_bounds = omega_bounds,
                         max_sim_time = max_sim_time,
                         command_time_range = command_time_range,
                         aircraft_config = aircraft_config,
                         action_bounds = action_bounds,
                         )

    def compute_reward(self):
        percent_error = (np.sum(np.abs(self.true_error)) / (self.omega_bounds[1]*3))
        return -min(percent_error, 1)

