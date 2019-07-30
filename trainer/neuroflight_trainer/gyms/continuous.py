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
                 max_sim_time = 60,
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 state_fn = None,
                 version = 0
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            max_sim_time = max_sim_time,
             state_fn = state_fn,
            version = version
        )
        self.max_rate = max_rate
        self.pulse_width = pulse_width
        self.first_step = True
        self.next_pulse_time = pulse_width

        self.step_max_y = np.zeros(4)
        self.step_min_y = np.ones(4) 
        self.in_band_step_counter = 0
        self.last_omega_target = np.zeros(4)
        self.last_command_y = np.zeros(4)
        self.command_did_change = False
        self.omega_target = np.zeros(3)


    def command_generator(self):
        if self.sim_time > self.next_pulse_time:
            self.command_start_time = self.sim_time

            self.command_counter = 0
            self.command_did_change = False
            self.last_command_y = self.y.copy()
            self.last_omega_target = self.omega_target.copy()

            #if self.version == 1:

            self.omega_target = self.sample_target()
            """
            self.omega_target = self.sample_target()
            if self.np_random.rand() < 0.25:
                self.omega_target = np.zeros(3)
            else:
                self.omega_target = self.sample_target()
            else:
            if (self.omega_target == np.zeros(3)).all():
                self.omega_target = self.sample_target()
            else:
                self.omega_target = np.zeros(3)
            """


            #self.omega_target = self.sample_target()
            self.next_pulse_time += self.pulse_width
            self.target_reached = np.array([False, False, False])
            #self.ts = [] #Track times
            #self.es = [] #Track errors
            self.command_ys = []
        else:
            self.command_counter += 1

    """
    def compute_reward(self):
        # Specific reward for continuous environment
        # called before command_generator
        r = super().compute_reward()
        step_time =  (self.sim_time-self.command_start_time) 

        if step_time > 0.5: # only care about amplitude after we settle
            self.step_max_y = np.maximum(self.y, self.step_max_y)
            self.step_min_y = np.minimum(self.y, self.step_min_y)
        else:
            self.step_max_y = np.zeros(4)
            self.step_min_y = np.ones(4) 
        #print ("T=", step_time, " Y=", self.y, " Min=", self.step_min_y, " Max=", self.step_max_y)


        decay = 1 - self.iteration/self.max_training_steps
        max_percent_threhold = 0.1
        static_threshold = max(10 * decay, 1)
        threshold = max(np.linalg.norm(self.omega_target) * max_percent_threhold * decay, np.linalg.norm([static_threshold]*3))

        if np.linalg.norm(self.true_error) <= threshold:
            self.in_band_step_counter += 1
            y_min_reward =  (1e3 * (1 - np.average(self.y))) ** 2
            r += y_min_reward
        else:
            self.in_band_step_counter = 0


        # Start of next pulse so add reward and reset anything thats
        # state for the step
        if self.sim_time > self.next_pulse_time:
            # Compute the amplitudes and take the largest
            max_amplitude = np.max(self.step_max_y - self.step_min_y)
            # Scale by num steps
            
            if max_amplitude < 0.20:
                a = (1-max_amplitude)
                amplitude_reward =  ((1000 * a )) ** 3
                #print ("{} Step over A={} R={}".format(step_time, a, a_penalty))
                #waves = self.oscillation_u_penalty()
                #print (self.sim_time, " r=", waves)
                #r -= waves**2
                #r -= a_penalty
                #r += amplitude_reward

            # Max steps in band is 2000
            self.in_band_step_counter = 0
        return r 
    """

    def step(self, action):
        # begin with a non-zero step
        if self.first_step:
            self.first_step = False
            self.omega_target = self.sample_target()
        return super().step(action)

    def reset(self):
        self.first_step = True
        self.next_pulse_time = self.pulse_width
        self.last_omega_target = np.zeros(4)
        self.omega_target = np.zeros(3)
        self.last_command_y = np.zeros(4)
        self.command_did_change = False
        self.command_counter = 0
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


        single_ax_mask = np.zeros(3)
        single_ax_mask[self.np_random.randint(0, 3)] = 1
        return self.np_random.randint(-self.max_rate, self.max_rate, size=3)# * single_ax_mask
        #return np.array([self.max_rate]*3) * self.np_random.choice([0,1], size=3) * self.np_random.choice([-1,1], size=3)


