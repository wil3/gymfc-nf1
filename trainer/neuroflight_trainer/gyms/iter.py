
import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time
from neuroflight_trainer.gyms.rewards import RewardEnv

class IterativeEnv(RewardEnv): 
    """ An environment that only ends when the sp is tracked within a threshold """
    def __init__(self,  
                 envelope_step = 10, # Could do this smarter/faster decreasing the step but then need to make some assumptions
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = 60
        )

        # what is the min required to fight gravity?
        self.envelope_step = envelope_step
        self.max_rate = 0
        self.outputs = []

        self.in_band_step_counter = 0
        self.in_band_step_goal = 0.5/self.stepsize

        self.band_step = 0.01
        self.current_band = 1

        self.num_commands = 1
        self.max_steps = 0
        self.min_error = np.array([1e6]*3)

        self.last_y = np.zeros(4)
        self.threshold = 0

    def print_stats(self):
        if self.iteration % 10000 == 0:
            print ("Step={} Max Rate={} Target={} Band={} Commands Issued={} Current Max Steps={} Curr Error={}".format(
                self.iteration, 
                self.max_rate,
                self.omega_target,
                self.threshold,
                self.num_commands, 
                self.max_steps,
            self.true_error))

    def step(self, action):
        # begin with a non-zero step
        if len(self.omega_target) == 0:
            self.last_omega_target = self.omega_target
            self.omega_target = self.sample_target()
        state, reward, done, dbg = super().step(action)

        # SHould be at least waht the noise is, dont go lower than 1
        min_fixed_threshold =  max(10 * self.current_band, 1)  
        self.threshold = np.maximum(np.abs(self.omega_target) * self.current_band, np.array([min_fixed_threshold]*3)) 

        self.min_error = np.minimum(self.min_error, np.abs(self.true_error))
        if (np.abs(self.true_error) <= self.threshold).all():
            self.in_band_step_counter += 1

            # Compute positive reward based on minimizing output and oscillation
            y_diff_coef = 1/1e3
            y_coef = 1/1e3
            max_diff = 0.1
            y_diff = np.abs(self.y - self.last_y)
            #print ("y=", self.y, " last y=", self.last_y, " diff=", y_diff, " reward=", max(max_diff - np.average(y_diff), 0))
            # Make this outa 1000, Max possible value is 1e3^2
            y_diff_normalized = (10e3 * max(max_diff - np.max(y_diff), 0)) ** 2
            # Max possible value is 1e3 ^ 2
            y_normalized = (1e3 * (1 - np.max(self.y))) ** 2
            #print ("\tE reward=", reward)
            reward += np.sum([
                y_diff_coef * y_diff_normalized, # Max -1
                y_coef * y_normalized 
            ])
            #print ("\t y diff ",y_diff_normalized, " y", y_normalized )
            #print (self.iteration, " In band count ", self.in_band_step_counter, " Target=", self.omega_target, " E=", self.true_error, " r=", reward)
        else:
            self.in_band_step_counter = 0

        

        # If we are in the band for the required number of steps
        # then end the episode, we win
        if  self.in_band_step_counter >= self.in_band_step_goal:
            self.current_band -= self.band_step

            self.max_steps = 0
            self.in_band_step_counter = 0
            self.num_commands += 1
            self.max_rate += self.envelope_step
            done = True
            self.omega_target = self.sample_target()
            print (self.iteration," Finished! New Sample=", self.omega_target, " Current band=", self.current_band)


        self.max_steps = max(self.max_steps, self.in_band_step_counter)

        self.print_stats()

        self.last_y = self.y.copy()
        return state, reward, done, dbg

    def command_generator(self):
        return 

    def reset(self):
        self.rising = True
        self.command_start_time = 0
        self.ts = [] #Track times
        self.es = [] #Track errors
        self.outputs = []
        self.in_band_step_counter = 0
        self.last_y = np.zeros(4)
        self.min_error = np.array([1e6]*3)
        return super().reset()

    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        
        return self.np_random.randint(-self.max_rate, self.max_rate + 1, size=3)

class IterativeErrDeltaErrEnv(IterativeEnv):
    def __init__(self,  
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6
                 ): 

        super().__init__(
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
