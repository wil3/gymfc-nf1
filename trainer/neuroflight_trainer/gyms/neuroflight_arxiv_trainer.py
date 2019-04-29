import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding

from gymfc.envs.fc_env import FlightControlEnv
import logging
logger = logging.getLogger("gymfc")


class GyroErrorGyroDeltaErrorEnv(FlightControlEnv, gym.Env):
    PWM_TOL = 1 #+- 1 microseconds
    def __init__(self,  
                 omega_bounds =[-math.pi, math.pi], 
                 max_sim_time = 1., 
                 noisefree=True,
                 sigma=0,
                 mode="train",
                 command_time=0,
                 command_time_off = [],
                 command_time_on = [],
                 aircraft_config=None): 

        print ("AC Config=", aircraft_config)

        self.seed()

        self.command_time_off = command_time_off
        self.command_time_on = command_time_on
        self.command_off_time = None

        self.command_time = command_time
        self.mode=mode 
        self.noisefree = noisefree
        self.noise_sigma = sigma
        self.omega_bounds = omega_bounds
        self.max_sim_time = max_sim_time


        #FIXME After SDF is parsed by parent grab it
        motor_count = 4
        self.motor_count = motor_count

        self.pwm_history = []
        self.pwm_history.append(np.zeros(4))
        self.target_reached = np.array([False, False, False])

        high = np.array([1.0] * motor_count)
        self.action_space = spaces.Box(-high, high, dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)

        super().__init__(aircraft_config=aircraft_config)
        self.command_sent = False
        self.pwm_output = np.zeros(4)

        if self.command_time == 0:
            self.omega_target = self.sample_target() 
        else:
            self.omega_target = np.zeros(3)

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.rate = np.zeros(3)

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high) 
        # Scale from [-1, 1] to [0:1]
        action = np.array([ ((m + 1) * 0.5) for m in action])

        self.pwm_output = action
        self.pwm_history.append(self.pwm_output)
        self.obs = self.step_sim(action)
        self.rate = self.obs[:]
        self.true_error = self.omega_target - self.rate
        if not self.noisefree:
            self.rate += self.np_random.normal(0, self.noise_sigma, size=3)

        self.measured_error = self.omega_target - self.rate

        done = self.sim_time >= self.max_sim_time
        reward, dbg = self.compute_reward()

        # TODO Log in Gymfc
        info = {"sim_time": self.sim_time, 
                "sp": self.omega_target, 
                #"current_rpy": self.omega_actual, 
                "pwm0":action[0], 
                "pwm1":action[1], 
                "pwm2":action[2], 
                "pwm3":action[3]
                }
        info.update({"debug": dbg})

        
        if len(self.command_time_on) > 0:
            if not self.command_off_time:
                self.command_off_time = self.np_random.uniform(*self.command_time_on)
            elif self.sim_time >= self.command_off_time: # Issue new command
                # Commands are executed as pulses, always returning to center
                if (self.omega_target == np.zeros(3)).all():
                    self.omega_target = self.sample_target() 
                    self.command_off_time = self.sim_time  + self.np_random.uniform(*self.command_time_on)
                else:
                    self.omega_target = np.zeros(3)
                    self.command_off_time = self.sim_time  + self.np_random.uniform(*self.command_time_off) 


        # call after state is called
        state = self.state()
        self.last_measured_error = self.measured_error
        self.last_true_error = self.true_error

        return state, reward, done, info

    def is_target_reached(self):
        return ((np.abs(self.rate) >= np.abs(self.omega_target) ) &
            (np.sign(self.rate) == np.sign(self.omega_target)))

    def compute_reward(self):
        dbg = {}
        epsilon = 1
        alpha = 300 
        beta = 0.5
        r = 0

        # Min = 1 Max = inf 
        # Error band = 25
        err = np.sum(np.power(self.true_error, 2))
        #err_scale = np.power(self.omega_bounds[1],2) * 3
        #err = np.clip(err/err_scale, 0, 1)
        r -= epsilon * err
        dbg["err"] = err

        threshold = np.maximum(
                                            np.abs(self.omega_target) * 0.03,
                                            np.array([5, 5, 5])
        ) 
        dbg["inband_threshold"] = np.array_str(threshold)

        inband = np.abs(self.true_error) < threshold 
        self.target_reached |= self.is_target_reached()


        # Change 3
        # we can make the conditoin for effort
        # not in band because this tells us we still 
        # have the power to reach the target so the agent
        # will be rewarded more than if in band which is hard during training
        #
        # Needs to be a reward to reward the agent to getting to the target
        # and not a penalty
        #if self.target_reached.all():
        # Bonus for decreasing effort
        effort = np.sum(self.pwm_output)/4000.
        dbg["effort_bonus"] = effort
        r +=  alpha * (1 - effort)

        # If in band get a larger reward for stable output
        # Has to be inband because we dont want a large reward 
        # to overpower the error penalty
        if inband.all() and len(self.pwm_history)>1:


            # Bonus for stability 
            last_two_outputs = self.pwm_history[-2:]
            pwm_diff = np.abs(np.diff(last_two_outputs, axis=0))
            dbg["pwm_diff"] = np.array_str(pwm_diff)
            max_diff = 100 * 100
            pwm_diff_scaled = np.clip(np.power(pwm_diff, 2), 0, max_diff)

            
            nonzero_mask = np.ones(4)
            # If the rate is non zero  then at least 2 motors must
            # be enabled
            if (self.omega_target != np.zeros(3)).any():
                num_motors_at_zero = np.sum(self.pwm_output == np.zeros(4))
                if (num_motors_at_zero > 2):
                    # If any are zero the result is zero 
                    nonzero_mask = np.product(last_two_outputs, axis=0) > 0

            pwm_bonus = beta * np.sum((max_diff - pwm_diff_scaled) * nonzero_mask)
            dbg["pwm_bonus"] = pwm_bonus
            r += pwm_bonus



        # Non-zero command, at least 2 motors should be on
        if (self.omega_target != np.zeros(3)).any():
            num_motors_at_zero = np.sum(self.pwm_output == np.zeros(4))
            if (num_motors_at_zero > 2):
                zero_penalty= 10000 * (num_motors_at_zero-2)
                dbg["pwm_zero_penalty"] = zero_penalty 
                r -= zero_penalty
        # This should never happen, it would only mean sp=0 and full throttle
        # Dont oversaturate ever
        
        saturation_penalty = 10000 * np.sum(self.pwm_output == np.array([1000, 1000, 1000, 1000]))
        dbg["saturation_penalty"] = saturation_penalty
        r-= saturation_penalty


        #if (self.omega_target == np.zeros(3)).all():
        #    r -= 10 * np.sum(self.pwm_output)


        return r, dbg

    def sample_target(self):
        """ Sample a random angular velocity """
        mask = np.zeros(3)
        mask[self.np_random.randint(3)] = 1
        return np.random.randint(self.omega_bounds[0], self.omega_bounds[1], size=3)


    def state(self):
        """ Get the current state """
        error_delta = (self.measured_error - self.last_measured_error)
        return np.concatenate([self.measured_error, error_delta]) 

    def reset(self, percent_done=0):
        self.measured_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.pwm_output = np.zeros(4)

        if self.command_time == 0:
            self.omega_target = self.sample_target() 
        else:
            self.omega_target = np.zeros(3)
        self.command_sent = False

        self.target_reached = np.array([False, False, False])
        self.pwm_history = []
        self.pwm_history.append(np.zeros(4))

        self.command_off_time = None

        self.obs = super(GyroErrorGyroDeltaErrorEnv, self).reset()

        return self.state()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def on_observation(self, ob):
        """ Callback that an observation is ready """
        return

    def on_reset(self):
        """ Callback that a reset is occuring. Implement this function to 
        reset specific environment states."""
        return

    def is_done(self):
        """ Return whether simulation is done 
        
        Returns:
            True if done"""
        return


    def desired_state(self):
        """ Returns the current desired state. Note will be called multiple times 
        throughout the task allowing for dynamically changing desired states therefore
        the designer should pay special attention when it is reset.

        Note: This may be a subset or different representation of the actual state.
        
        Returns:
            A numpy array representing the current desired state."""
        return
