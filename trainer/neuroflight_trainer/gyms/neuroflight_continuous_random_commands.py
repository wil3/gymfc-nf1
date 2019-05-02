import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv

class GyroErrorGyroDeltaErrorNoReturnToZeroEnv(FlightControlEnv):
    PWM_TOL = 1 #+- 1 microseconds
    def __init__(self,  
                 omega_bounds = [], 
                 max_command_change = 0,
                 max_sim_time = 1., 
                 command_time_range=[0.1, 1.5],
                 aircraft_config=None): 
        """
        Create a training environment in which the desired angular velcity is continuous.

        After initializing this environment the agent should call seed() and then reset()
        so the seed will be used for sampling the desired state
        """

        print ("AC Config=", aircraft_config)

        #XXX This must be called here so the the variables get initialized
        self.seed()

        self.max_command_change = max_command_change
        self.command_time_range = command_time_range 
        self.next_command_time = self.np_random.uniform(*self.command_time_range)

        self.omega_bounds = omega_bounds
        self.max_sim_time = max_sim_time

        # Used to keep track of the outputs so it can be used to 
        # analyze the oscillations
        self.output_history = []
        self.output_history.append(np.zeros(4))
        self.target_reached = np.array([False, False, False])
        self.y = np.zeros(4)

        super().__init__(aircraft_config=aircraft_config, verbose=False)
        high = np.array([1.0] * self.motor_count)
        self.action_space = spaces.Box(-high, high, dtype=np.float32)
        # TODO make this dynamic based on whats enabled
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(14,), dtype=np.float32)

        self.command_sent = False

        # Initialize to some random velocity
        self.omega_target =  np.random.randint(-max_command_change, max_command_change, size=3) 

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.imu_angular_velocity_rpy = np.zeros(3)


    def _action_to_control_signal(self, action):
        """ Action output is going to be the NN output which if 
        from tanh will be [-1:1] and will need to be converted to [0:1]"""

        return np.array([ ((m + 1) * 0.5) for m in action])
        
    def step(self, action):
        #FIXME What should be the action range 0-1?
        action = np.clip(action, self.action_space.low, self.action_space.high) 

        y = self._action_to_control_signal(action)
        self.y = y

        self.output_history.append(y)
        self.obs = self.step_sim(y)
        self.true_error = self.omega_target - self.imu_angular_velocity_rpy
        self.measured_error = self.omega_target - self.imu_angular_velocity_rpy

        done = self.sim_time >= self.max_sim_time
        reward, dbg = self.compute_reward()

        # TODO Log in Gymfc
        info = {"sim_time": self.sim_time, 
                "sp": self.omega_target, 
                #"current_rpy": self.omega_actual, 
                "y0":y[0], 
                "y1":y[1], 
                "y2":y[2], 
                "y3":y[3]
                }
        info.update({"debug": dbg})

        """ We are changing how the target is selected. It is possible is returning to 
        zero in which the agent has to do nothing can cause them to wait to do nothing.

        If we change this to continually changing the setpoint...although maybe not as
        realistic will prevent this behavior
        """
        
        if self.sim_time >= self.next_command_time: # Issue new command
            self.next_command_time = self.sim_time + self.np_random.uniform(*self.command_time_range)
            self.omega_target = self.sample_target() 
            self.target_reached = np.array([False, False, False])


        # call after state is called
        state = self.state()
        self.last_measured_error = self.measured_error
        self.last_true_error = self.true_error

        return state, reward, done, info

    def is_target_reached(self):
        return ((np.abs(self.imu_angular_velocity_rpy) >= np.abs(self.omega_target) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))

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
        if self.target_reached.all():
            # Bonus for decreasing effort
            effort = np.sum(self.y)/4.0
            dbg["effort_bonus"] = effort
            r +=  alpha * (1 - effort)

        # If in band get a larger reward for stable output
        # Has to be inband because we dont want a large reward 
        # to overpower the error penalty
        if inband.all() and len(self.output_history)>1:


            # Bonus for stability 
            last_two_outputs = self.output_history[-2:]
            y_diff = np.abs(np.diff(last_two_outputs, axis=0))
            dbg["y_diff"] = np.array_str(y_diff)
            max_diff = 100 * 100
            y_diff_scaled = np.clip(np.power(y_diff, 2), 0, max_diff)

            
            nonzero_mask = np.ones(4)
            # If the rate is non zero  then at least 2 motors must
            # be enabled
            if (self.omega_target != np.zeros(3)).any():
                num_motors_at_zero = np.sum(self.y == np.zeros(4))
                if (num_motors_at_zero > 2):
                    # If any are zero the result is zero 
                    nonzero_mask = np.product(last_two_outputs, axis=0) > 0

            delta_y_bonus = beta * np.sum((max_diff - y_diff_scaled) * nonzero_mask)
            dbg["delta_y_bonus"] = delta_y_bonus
            r += delta_y_bonus



        # Non-zero command, at least 2 motors should be on
        if (self.omega_target != np.zeros(3)).any():
            num_motors_at_zero = np.sum(self.y == np.zeros(4))
            if (num_motors_at_zero > 2):
                zero_penalty= 10000 * (num_motors_at_zero-2)
                dbg["y_zero_penalty"] = zero_penalty 
                r -= zero_penalty
        # This should never happen, it would only mean sp=0 and full throttle
        # Dont oversaturate ever
        
        #saturation_penalty = 10000 * np.sum(self.y == np.ones(4)))
        #dbg["saturation_penalty"] = saturation_penalty
        #r-= saturation_penalty


        #if (self.omega_target == np.zeros(3)).all():
        #    r -= 10 * np.sum(self.pwm_output)


        return r, dbg

    def sample_target(self):
        """ Sample a random angular velocity """
        delta = np.random.randint(0, self.max_command_change, size=3) * np.random.choice([-1, 1], 3)
        # Make sure we dont exceed these thresholds
        return np.clip(self.omega_target + delta, self.omega_bounds[0], self.omega_bounds[1])


    def state(self):
        """ Get the current state """
        state = self.obs.copy()
        # 0..2 angular velocity
        state[:3] -= self.omega_target
        # Acceleration
        
        # Orientation [-1, 1]

        # Motor Velocity [0 , max rpm]
        return state 

    def reset(self, percent_done=0):
        self.measured_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.y = np.zeros(4)

        self.omega_target = self.sample_target() 

        self.target_reached = np.array([False, False, False])
        self.output_history = []
        self.output_history.append(np.zeros(4))

        self.obs = super().reset()
        self.measured_error = self.omega_target - self.imu_angular_velocity_rpy

        return self.state()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

