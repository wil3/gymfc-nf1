import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding

from gymfc.envs.fc_env import FlightControlEnv
import logging
logger = logging.getLogger("gymfc")
import time

class GyroErrorGyroDeltaErrorEnv(FlightControlEnv, gym.Env):
    PWM_TOL = 1 #+- 1 microseconds
    def __init__(self,  
                 omega_bounds =[-math.pi, math.pi], 
                 max_sim_time = 1., 
                 sigma=0,
                 mode="train",
                 command_time_off = [],
                 command_time_on = [],
                 aircraft_config=None): 

        print ("AC Config=", aircraft_config)


        self.command_time_off = command_time_off
        self.command_time_on = command_time_on
        self.command_off_time = None

        self.mode=mode 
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

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.rate = np.zeros(3)

    def step(self, action):
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        if len(self.omega_target) == 0:
            self.omega_target = self.sample_target()


        action = np.clip(action, self.action_space.low, self.action_space.high) 
        # Scale from [-1, 1] to [0:1]
        action = np.array([ ((m + 1) * 0.5) for m in action])

        self.pwm_output = action
        self.pwm_history.append(self.pwm_output)
        self.obs = self.step_sim(action)
        self.rate = self.imu_angular_velocity_rpy



        self.true_error = self.omega_target - self.rate
        if self.noise_sigma != 0:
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
        inband_percent = 0.05#0.03

        # Min = 1 Max = inf 
        # Error band = 25
        err = np.sum(np.power(self.true_error, 2))
        #err_scale = np.power(self.omega_bounds[1],2) * 3
        #err = np.clip(err/err_scale, 0, 1)
        r -= epsilon * err
        dbg["err"] = err

        threshold = np.maximum(
                                            np.abs(self.omega_target) * inband_percent,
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
            effort = np.average(self.pwm_output)
            dbg["effort_bonus"] = effort
            r +=  alpha * (1 - effort)

        # If in band get a larger reward for stable output
        # Has to be inband because we dont want a large reward 
        # to overpower the error penalty
        if inband.all() and len(self.pwm_history)>1:


            # Bonus for stability 
            last_two_outputs = self.pwm_history[-2:]

            # For range 0-1, max diff is 1
            pwm_diff = 100 * np.abs(np.diff(last_two_outputs, axis=0))
            dbg["pwm_diff"] = np.array_str(pwm_diff)

            # 10% per time step
            max_diff = 10 * 10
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
            print ("PWM Bonus=", pwm_bonus)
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
        
        saturation_penalty = 10000 * np.sum(self.pwm_output == np.ones(4))
        dbg["saturation_penalty"] = saturation_penalty
        r-= saturation_penalty


        #if (self.omega_target == np.zeros(3)).all():
        #    r -= 10 * np.sum(self.pwm_output)


        return r, dbg

    def sample_target(self):
        """ Sample a random angular velocity """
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

        self.omega_target = self.sample_target() 
        self.command_sent = False

        self.target_reached = np.array([False, False, False])
        self.pwm_history = []
        self.pwm_history.append(np.zeros(4))

        self.command_off_time = None

        self.obs = super().reset()

        return self.state()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]


class ArxivGymFCv2Port(FlightControlEnv, gym.Env):
    PWM_TOL = 1 #+- 1 microseconds
    GOAL_TARGET = 0
    GOAL_RATE_OSCILLATION = 1

    def __init__(self,  
                 omega_bounds = [-800, 800], 
                 max_command_change = 0,
                 max_sim_time = 30., 
                 command_time_range=[0.5, 2.0],
                 aircraft_config=None,
                 min_acceleration=1000 # What is the acceleration in deg/s^2?
                 ): 
        """
        Create a training environment in which the desired angular velcity is continuous.

        After initializing this environment the agent should call seed() and then reset()
        so the seed will be used for sampling the desired state
        """

        print ("AC Config=", aircraft_config)

        #XXX This must be called here so the the variables get initialized
        #self.seed()

        self.np_random = None
        self.GOAL = self.GOAL_TARGET
        self.command_counter = 0
        self.target_reached_goal = 12
        self.target_reached_counter = 0


        self.dbg = {}
        self.iteration = 0
        self.oscillation_reward_frequency = 100

        self.min_acceleration = min_acceleration
        self.velocity_final_deadline = []
        self.max_command_change = max_command_change
        self.command_time_range = command_time_range 

        self.omega_bounds = omega_bounds
        self.max_sim_time = max_sim_time

        # Used to keep track of the outputs so it can be used to 
        # analyze the oscillations
        self.output_history = []
        self.output_history.append(np.zeros(4))
        self.target_reached = np.array([False, False, False])
        self.y = np.zeros(4)

        self.begin_command_time = 0
        self.next_command_time  = 0

        self.step_rates = []
        self.step_u = []

        super().__init__(aircraft_config=aircraft_config, verbose=False)
        self.command_sent = False

        # Initialize to some random velocity
        self.omega_target = [] #self.sample_target() 

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.imu_angular_velocity_rpy = np.zeros(3)
        self.initial_velocity = np.zeros(3)

        #self.action_space = spaces.Box(np.zeros(4), np.ones(4), dtype=np.float32)
        self.action_space = spaces.Box(-np.ones(4), np.ones(4), dtype=np.float32)


        self.action = self.action_space.low 

        # TODO make this dynamic based on whats enabled
        # self.num_inputs = 3
        self.num_inputs = len(self.state())
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.num_inputs,), dtype=np.float32)



    def _action_to_control_signal(self, action):
        """ Action output is going to be the NN output which if 
        from tanh will be [-1:1] and will need to be converted to [0:1]"""

        return np.array([ ((m + 1) * 0.5) for m in np.clip(action, -1, 1)])
        
    def step(self, action):
        self.action = action 
        # XXX seed must be called to initialize the RNG which means
        # this can't be set in the constructor
        # Set it here if the user didn't call reset first.
        #

        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)

        if len(self.omega_target) == 0:
            self.omega_target = self.sample_target()

        if self.next_command_time == 0:
            self.next_command_time = self.np_random.uniform(*self.command_time_range)
            # t = Vf - Vi/a
            self.velocity_final_deadline =  np.abs(self.omega_target - self.imu_angular_velocity_rpy)/self.min_acceleration
            self.begin_command_time = self.sim_time

        #self.y = action
        self.y = self._action_to_control_signal(action)

        self.output_history.append(self.y)
        self.obs = self.step_sim(self.y)
        self.true_error = self.omega_target - self.imu_angular_velocity_rpy
        self.measured_error = self.omega_target - self.imu_angular_velocity_rpy

        done = self.sim_time >= self.max_sim_time



        self.step_rates.append(self.imu_angular_velocity_rpy)
        self.step_u.append(self.y)

        self.target_reached |= self.is_target_reached()

        reward = self.compute_reward()

        # We are changing how the target is selected. It is possible is returning to 
        # zero in which the agent has to do nothing can cause them to wait to do nothing.
        # 
        # If we change this to continually changing the setpoint...although maybe not as
        # realistic will prevent this behavior
        #
        #if  self.iteration != 0 and (self.iteration % self.oscillation_reward_frequency) == 0:
        #    reward += (1000 * self.oscillation_penalty())
            #reward += (1000 * self.oscillation_u_penalty())
        #    self.step_rates = []
        #    self.step_u = []

        
        if self.sim_time >= self.next_command_time: # Issue new command
            if len(self.step_rates) > 0:
                rate_penalty = (1 * self.oscillation_penalty())
                self.dbg["rate_oscillation_penalty"] = rate_penalty
                #reward += rate_penalty
                output_penalty = (1000 * self.oscillation_u_penalty())
                #self.dbg["output_oscillation_penalty"] = output_penalty 
                #reward += output_penalty 
            
                self.step_rates = []
                self.step_u = []
                #if self.target_reached.all():
                #    reward += 1000 * (1 - np.average(self.step_u))


            self.next_command_time = self.sim_time + self.np_random.uniform(*self.command_time_range)
            self.omega_target = self.sample_target() 
            self.begin_command_time = self.sim_time
            self.velocity_final_deadline =  np.abs(self.omega_target - self.imu_angular_velocity_rpy)/self.min_acceleration

            self.target_reached = np.array([False, False, False])

            self.initial_velocity = self.imu_angular_velocity_rpy
            self.command_counter += 1



        # call after state is called
        state = self.state()
        self.last_measured_error = self.measured_error
        self.last_true_error = self.true_error

        self.iteration += 1

        return state, reward, done, {}

    def is_target_reached(self):
        threshold = np.maximum(
                                            np.abs(self.omega_target) * 0.1,
                                            np.array([5, 5, 5])
        ) 
        return ((np.abs(self.imu_angular_velocity_rpy) >= (np.abs(self.omega_target) - threshold) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))

    def oscillation_u_penalty(self):
        signal = np.array(self.step_u)# * 1000.0
        m1 = signal[:,0]
        m2 = signal[:,1]
        m3 = signal[:,2]
        m4 = signal[:,3]



        N = len(m1) 
        T = self.stepsize
        penalty = 0
        for m in [m1, m2, m3, m4]:
            f = np.linspace(0, 1 / T, N)[:N // 2]
            fft = np.fft.fft(m)
            amp = np.abs(fft)[:N // 2] * 1 / N
            prod = f * amp
            i = np.argmax(prod)
            #print (" Motor f=", f[i], " A=", amp[i])
            f_cutoff = 10
            index = 0
            for i in range(len(f)):
                if f[i] > f_cutoff:
                    index = i
                    break
            penalty += np.sum(prod[index:])
        return -penalty


    def oscillation_penalty(self):
        """
        Minimize any f > 1
        """
        signal = np.array(self.step_rates)
        r = signal[:,0]
        p = signal[:,1]
        y = signal[:,2]

        N = len(r) 
        T = self.stepsize
        penalty = 0
        for ax in [r,p,y]:
            f = np.linspace(0, 1 / T, N)[:N // 2]
            fft = np.fft.fft(ax)
            amp = np.abs(fft)[:N // 2] * 1 / N

            index = 0
            for i in range(len(f)):
                if f[i] > 1:
                    index = i
                    break
            prod = f * amp


            penalty += np.sum(prod[index:])
        return -penalty


    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        # Beta is [0-1] scale to [-1, 1]
        return np.round((self.np_random.beta(2,2, size=3)-0.5)* 2 * self.omega_bounds[1])


    def state(self):
        """ Get the current state """
        error_delta = (self.measured_error - self.last_measured_error)

        MAX_ERROR = self.omega_bounds[1] * 1.1
        scaled_error = np.clip(self.measured_error/MAX_ERROR, -1.0, 1.0)
        scaled_delta = np.clip(error_delta/MAX_ERROR, -1.0, 1.0)

        return np.concatenate([scaled_error, scaled_delta]) #, scaled_vel])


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
        effort = np.average(self.y)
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
                num_motors_at_zero = np.sum(self.y == np.zeros(4))
                if (num_motors_at_zero > 2):
                    # If any are zero the result is zero 
                    nonzero_mask = np.product(last_two_outputs, axis=0) > 0

            pwm_bonus = beta * np.sum((max_diff - pwm_diff_scaled) * nonzero_mask)
            dbg["pwm_bonus"] = pwm_bonus
            r += pwm_bonus



        # Non-zero command, at least 2 motors should be on
        if (self.omega_target != np.zeros(3)).any():
            num_motors_at_zero = np.sum(self.y == np.zeros(4))
            if (num_motors_at_zero > 2):
                zero_penalty= 10000 * (num_motors_at_zero-2)
                dbg["pwm_zero_penalty"] = zero_penalty 
                r -= zero_penalty
        # This should never happen, it would only mean sp=0 and full throttle
        # Dont oversaturate ever
        
        saturation_penalty = 10000 * np.sum(self.y == np.ones(4))
        dbg["saturation_penalty"] = saturation_penalty

        # XXX I dont think we should have this
        r-= saturation_penalty


        #if (self.omega_target == np.zeros(3)).all():
        #    r -= 10 * np.sum(self.pwm_output)


        return r, dbg

    def reset(self, percent_done=0):
        self.dbg = {}
        self.measured_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.y = np.zeros(4)

        self.omega_target = self.sample_target() 

        self.target_reached = np.array([False, False, False])
        self.output_history = []
        self.output_history.append(np.zeros(4))
        self.step_rates = []
        self.step_u = []
        self.velocity_final_deadline = []
        self.obs = super().reset()
        self.measured_error = self.omega_target - self.imu_angular_velocity_rpy

        self.initial_velocity = np.zeros(3)
        self.begin_command_time = 0
        self.next_command_time = 0

        self.iteration = 0
        return self.state()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]
