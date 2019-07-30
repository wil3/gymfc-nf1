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
                 aircraft_config=None,
                 action_bounds = [0, 1],
                 state_fn = None,
                 num_pulses = 2,
                 max_sim_time = 1,
                 ): 


        #max_sim_time = 2 * width
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            max_sim_time = max_sim_time,
            state_fn = state_fn
        )

        # what is the min required to fight gravity?
        self.max_rate = max_rate
        self.step_width = width
        self.rising = True
        self.command_start_time = 0
        self.outputs = []
        self.omega_target = np.zeros(3)
        self.next_pulse_time = 0.512#self.step_width/2

    def command_generator(self):
        if self.sim_time > self.next_pulse_time:
            #if self.noise_sigma != 0:
                #self.throttle = self.np_random.uniform(0, self.max_throttle)

            self.command_counter = 0
            if (self.omega_target == np.zeros(3)).all():
                self.omega_target = self.sample_target()
                self.next_pulse_time += self.step_width
            else:
                self.omega_target = np.zeros(3)
                self.next_pulse_time += self.step_width
            #self.omega_target *= -1
            #self.omega_target = self.sample_target()
            self.command_start_time = self.sim_time
            self.rising = False
        else:
            self.command_counter += 1


    """
    def compute_reward(self):
        self.outputs.append(self.y)
        r1 = 0
        if ((self.sim_time > self.step_width and self.rising) or  
                (self.sim_time >= self.max_sim_time)):
            r1 = np.sum(self.outputs)
            print ("T=", self.sim_time, " r=", r1)
            self.outputs = []

        r = super().compute_reward()

        return r - r1
    """

    def reset(self):
        self.rising = True
        self.command_start_time = 0
        self.outputs = []
        #self.omega_target = self.sample_target() 
        self.omega_target = np.zeros(3)
        self.next_pulse_time = 0.512#self.step_width/2
        return super().reset()

    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        # Beta is [0-1] convert to [-1, 1] then scale by max rate 
        mask = np.zeros(3)
        mask[self.np_random.randint(0, 3)] = 1

        
        #return self.np_random.randint(-self.max_rate, self.max_rate, size=3)# * mask
        return self.np_random.normal(0, self.max_rate, size=3)# * mask


