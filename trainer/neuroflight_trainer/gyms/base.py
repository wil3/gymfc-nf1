import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time

class BaseEnv(FlightControlEnv, gym.Env):
    def __init__(self,  
                 aircraft_config=None,
                 action_bounds = [0, 1],
                 max_sim_time = 30,
                 state_fn = None,
                 version = 0
                 ): 
        """
        Create a training environment in which the desired angular velcity is continuous.

        After initializing this environment the agent should call seed() and then reset()
        so the seed will be used for sampling the desired state
        """

        np.set_printoptions(precision=3)
        self.max_allow_rpy = 3000

        self.version = version
        self.state_fn = state_fn
        self.noise_sigma = 0
        print ("Version=", self.version)
        print ("AC Config=", aircraft_config)
        

        #XXX This must be called here so the the variables get initialized
        #self.seed()

        self.action_bounds = action_bounds
        self.np_random = None
        self.dbg = {}
        self.iteration = 0

        self.max_rpm = 2194 * 9.55
        self.max_sim_time = max_sim_time

        # Used to keep track of the outputs so it can be used to 
        # analyze the oscillations
        self.output_history = []
        self.output_history.append(np.zeros(4))
        self.command_ys = []
        self.y = np.zeros(4)
        self.last_y = np.zeros(4)
        self.last_omega_target = np.zeros(3)
        self.last_imu_angular_velocity_rpy = np.zeros(3) #This is the true value
        self.gyro = np.zeros(3) # This is the measurement with possible noise 
        self.last_gyro = np.zeros(3)
        self.ep_counter = 0
        self.command_counter = 0

        super().__init__(aircraft_config=aircraft_config, verbose=False)


        # Initialize to some random velocity
        self.omega_target = np.zeros(3)

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.imu_angular_velocity_rpy = np.zeros(3)
        self.imu_orientation_quat = np.array([0, 0, 0, 1])

        self.last_throttle = np.zeros(4)

        num_inputs = len(self.state_fn(self))
        self.action_space = spaces.Box(-np.ones(4), np.ones(4), dtype=np.float32)
        #self.action_space = spaces.Box(np.array([self.action_bounds[0]]*4), np.array([self.action_bounds[1]]*4), dtype=np.float32)
        self.action = self.action_space.low 
        
        self.target_noise_sigma = 3 
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(num_inputs,), dtype=np.float32)
        self.throttle = 0
        self.max_throttle = 0.25
        self.last_action = np.zeros(4)

    def step(self, action):
        """
        if self.np_random.uniform(0, 1) < 0.1:
            self.action = self.last_action
        else:
            self.action = action 
        """
        self.action = action.copy()

        # XXX seed must be called to initialize the RNG which means
        # this can't be set in the constructor
        # Set it here if the user didn't call reset first.
        #

        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
            #if self.noise_sigma != 0:
            #    self.throttle = self.np_random.uniform(0, self.max_throttle)

        self.y = self.action_to_control_signal(self.action, self.action_bounds[0], self.action_bounds[1])


        # XXX New, mix in additional, proportional throttle
        #min_throttle = 0.16 # this should have the drone hover
        """
        # This is whats available
        available_control = 1 - np.max(self.y)
        if available_control >= min_throttle:
            # Add the minimum is theres space
            self.throttle = np.array([min_throttle]*4)
        else:
            mix = min_throttle - available_control
            self.throttle = np.array([mix]*4)
        """
        min_throttle = 0.12 # this should have the drone hover
        self.dbg["throttle"] = self.throttle
        y = np.minimum(self.throttle + self.y, np.ones(4))

        #self.output_history.append(self.y)
        self.command_ys.append(self.y)

        #if self.version == 2 or self.version == 3:
        self.obs = self.step_sim(self.y)
        #else:
        #self.obs = self.step_sim(y)

        self.true_error = self.omega_target - self.imu_angular_velocity_rpy

        if self.noise_sigma != 0:
            #noise_target = self.omega_target + self.np_random.normal(0, self.target_noise_sigma, size=3)
            r_noise = self.np_random.normal(-0.25465, 1.3373)
            p_noise = self.np_random.normal(0.241961, 0.9990)
            y_noise = self.np_random.normal(0.07906, 1.45168)
            noise = 1 * np.array([r_noise, p_noise, y_noise])

            self.gyro = self.imu_angular_velocity_rpy.copy() + noise            
            self.measured_error = self.omega_target - self.gyro
        else:
            self.gyro = self.imu_angular_velocity_rpy.copy()
            self.measured_error = self.true_error.copy()

        #np.max(np.abs(omega_target))
        done = self.sim_time >= self.max_sim_time 
        


        if done:
            self.ep_counter += 1

        if (np.abs(self.measured_error) == np.inf).any() or (np.abs(self.last_measured_error) == np.inf).any():
            print ("Obs=", self.obs)
            print ("State Message=", self.state_message)
            print ("Error: RPY=",self.imu_angular_velocity_rpy )
            print ("Measured=", self.measured_error)
            print ("Last=", self.last_measured_error)
        reward = self.compute_reward()

        #if (np.abs(self.imu_angular_velocity_rpy) > self.max_allow_rpy).any():
        #    print ("t=", self.sim_time, " Out of bounds at ", self.imu_angular_velocity_rpy)
        #    done = True

        #if done:
        #    reward += self.sim_time * 1e6

        self.command_generator()

        # call after state is called
        state = self.state_fn(self)

        self.last_measured_error = self.measured_error.copy()
        self.last_true_error = self.true_error.copy()
        self.iteration += 1


        self.last_action = self.action.copy()
        self.last_y = self.y.copy()
        self.last_gyro = self.gyro.copy()
        self.last_imu_angular_velocity_rpy = self.imu_angular_velocity_rpy.copy()
        return state, reward, done, {}

    def action_to_control_signal(self, action, action_low, action_high, y_low=0, y_high=1):
        """ Action output is going to be the NN output which if 
        from tanh will be [-1:1] and will need to be converted to [0:1]"""

        ac = np.clip(action, action_low, action_high)
        return ((y_high - y_low) * (ac - action_low) / (action_high - action_low)) + y_low

    def reset(self):
        self.dbg = {}
        self.measured_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.last_omega_target = np.zeros(3)
        self.last_gyro = np.zeros(3)
        self.last_imu_angular_velocity_rpy = np.zeros(3)
        self.gyro = np.zeros(3)
        self.y = np.zeros(4)
        self.last_y = np.zeros(4)
        #self.omega_target = self.sample_target() 
        self.output_history = []
        self.output_history.append(np.zeros(4))
        self.command_ys = []
        self.iteration = 0

        self.last_throttle = np.zeros(4)
        self.obs = super().reset()
        self.command_counter = 0

        self.last_action = np.zeros(4)
        #if self.noise_sigma != 0:
        #    self.throttle = self.np_random.uniform(0, 0.25)
        return self.state_fn(self)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

