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
                 num_inputs = 6,
                 state_fn = None
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = max_sim_time,
             state_fn = state_fn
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
            self.command_ys = []

    def compute_reward(self):
        # Specific reward for continuous environment
        # called before command_generator
        r = super().compute_reward()
        step_time =  (self.sim_time-self.command_start_time) 

        # Whats min step time?
        if step_time > 0.5:
            self.step_max_y = np.maximum(self.y, self.step_max_y)
            self.step_min_y = np.minimum(self.y, self.step_min_y)
        else:
            # reset
            self.step_max_y = np.zeros(4)
            self.step_min_y = np.ones(4) 
        #print ("T=", step_time, " Y=", self.y, " Min=", self.step_min_y, " Max=", self.step_max_y)

        # Start of next pulse so add reward
        if self.sim_time > self.next_pulse_time:
            a = np.max(self.step_max_y - self.step_min_y)
            # Scale by num steps
            a_penalty = (self.pulse_width/self.stepsize) * (1000 * a) ** 2
            #print ("{} Step over A={} R={}".format(step_time, a, a_penalty))
            waves = self.oscillation_u_penalty()
            #print (self.sim_time, " r=", waves)
            r -= waves**2
            #r -= a_penalty
        return r 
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
        mask = np.zeros(3)
        mask[self.np_random.randint(0, 3)] = 1
        return self.np_random.randint(-self.max_rate, self.max_rate, size=3) * mask


