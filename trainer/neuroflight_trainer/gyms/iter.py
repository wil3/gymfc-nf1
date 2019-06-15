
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
                 envelope_step = 100, # Could do this smarter/faster decreasing the step but then need to make some assumptions
                 aircraft_config=None,
                 action_bounds = [-1, 1],
                 num_inputs = 6,
                 state_fn = None
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = 180,
            state_fn = state_fn
        )

        self.envelop_count = 1
        # what is the min required to fight gravity?
        self.envelope_step = envelope_step
        self.max_rate = 100

        self.in_band_step_counter = 0
        self.in_band_step_goal = 0.5/self.stepsize

        self.band_step = 0.05
        self.current_band = 1

        self.num_commands = 1
        self.max_steps = 0

        self.last_y = np.zeros(4)
        self.threshold = 0

        self.command_step_count = 0

        self.omega_target = []

        self.min_threshold =  3

    def print_stats(self):
        if self.iteration % 10000 == 0:
            print ("Step={} Max Rate={} Target={} Band={} Current Max Steps={} Curr Error={}".format(
                self.iteration, 
                self.max_rate,
                self.omega_target,
                self.threshold,
                self.max_steps,
            self.true_error))

    def step(self, action):


        # Initialize
        if len(self.omega_target) == 0:
            self.omega_target = self.sample_target()
            self.threshold = max(np.linalg.norm(self.omega_target) * self.current_band, self.min_threshold)

        state, reward, done, dbg = super().step(action)

        # SHould be at least waht the noise is, dont go lower than 1
        # min_fixed_threshold =  max(10 * self.current_band, 1)  
        #self.threshold = np.maximum(np.abs(self.omega_target) * self.current_band, np.array([min_fixed_threshold]*3)) 

        # Use the norm because then it wont get stuck by just one
        # axis, this gives more overall performance
        if np.linalg.norm(self.true_error) <= max(np.linalg.norm(self.omega_target) * 0.1, self.min_threshold):
            y_normalized = (1e3 * (1 - np.max(self.y))) ** 2
            reward += np.sum([
                #y_diff_coef * y_diff_normalized, # Max -1
                y_normalized 
            ])

        if np.linalg.norm(self.true_error) <= self.threshold:
        #if (np.abs(self.true_error) <= self.threshold).all():
            self.in_band_step_counter += 1

            """
            # If your in the band you get a positive reward
            # Compute positive reward based on minimizing output and oscillation
            y_diff_coef = 1/1e3
            y_coef = 1/1e4
            max_diff = 0.1
            # Make this outa 1000, Max possible value is 1e3^2
            #y_diff_normalized = (10e3 * max(max_diff - np.max(y_diff), 0)) ** 2
            # Max possible value is 1e3 ^ 2
            reward += np.sum([
                #y_diff_coef * y_diff_normalized, # Max -1
                y_coef * y_normalized 
            ])
            """
        else:
            self.in_band_step_counter = 0

        
        y_diff = np.abs(self.y - self.last_y)
        reward -= 100 * np.max(y_diff)
        self.command_step_count += 1


        # If we are in the band for the required number of steps
        # then end the episode, we win
        if  self.in_band_step_counter >= self.in_band_step_goal:
            done = True # End episode early
            if self.current_band <= 0.01:
                self.max_rate += self.envelope_step
                self.envelop_count += 1
                # Reset band
                self.current_band = 1/self.envelop_count**2 
                print("{} Increasing envelope! Next band {}".format(self.iteration, self.current_band))
            else: # Keep decing band
                self.current_band -= self.band_step
                print ("{} Finished in band, Next band {} ".format(self.iteration, self.current_band) )

        self.max_steps = max(self.max_steps, self.in_band_step_counter)
        self.print_stats()
        self.last_y = self.y.copy()
        return state, reward, done, dbg

    def command_generator(self):
        return 

    def reset(self):
        self.in_band_step_counter = 0
        self.last_y = np.zeros(4)

        self.max_steps = 0
        self.command_step_count = 0
        self.in_band_step_counter = 0

        self.omega_target = self.sample_target()
        self.threshold = max(np.linalg.norm(self.omega_target) * self.current_band, self.min_threshold)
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

class IterativeErrQuatEnv(IterativeEnv):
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
        err_rad = np.array(list(map(math.radians, self.measured_error))) / math.radians(1000)
        last_err_rad = np.array(list(map(math.radians, self.last_measured_error)))
        error_delta = (err_rad - last_err_rad)
        q = self.imu_orientation_quat
        return np.concatenate([err_rad, q]) 
