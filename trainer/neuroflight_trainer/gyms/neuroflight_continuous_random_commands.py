import math
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gymfc.envs.fc_env import FlightControlEnv
import time

class GyroErrorGyroDeltaErrorNoReturnToZeroEnv(FlightControlEnv, gym.Env):
    PWM_TOL = 1 #+- 1 microseconds
    GOAL_TARGET = 0
    GOAL_RATE_OSCILLATION = 1

    def __init__(self,  
                 omega_bounds = [-800, 800], 
                 max_command_change = 0,
                 max_sim_time = 30., 
                 command_time_range=[0.5, 2.0],
                 aircraft_config=None,
                 min_acceleration=1000, # What is the acceleration in deg/s^2?
                 action_bounds = [0, 1]
                 ): 
        """
        Create a training environment in which the desired angular velcity is continuous.

        After initializing this environment the agent should call seed() and then reset()
        so the seed will be used for sampling the desired state
        """

        print ("AC Config=", aircraft_config)

        #XXX This must be called here so the the variables get initialized
        #self.seed()

        self.action_bounds = action_bounds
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

        #self.action_space = spaces.Box(np.zeros(4), np.ones(4), dtype=np.float32)
        self.action_space = spaces.Box(np.array([self.action_bounds[0]]*4), np.array([self.action_bounds[1]]*4), dtype=np.float32)
        self.action = self.action_space.low 

        # TODO make this dynamic based on whats enabled
        # self.num_inputs = 3
        self.num_inputs = 14
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.num_inputs,), dtype=np.float32)

        self.command_sent = False

        # Initialize to some random velocity
        self.omega_target = [] #self.sample_target() 

        self.measured_error = np.zeros(3)
        self.true_error = np.zeros(3)
        self.last_measured_error = np.zeros(3)
        self.last_true_error = np.zeros(3)
        self.imu_angular_velocity_rpy = np.zeros(3)
        self.initial_velocity = np.zeros(3)


    def action_to_control_signal(self, action, action_low, action_high):
        """ Action output is going to be the NN output which if 
        from tanh will be [-1:1] and will need to be converted to [0:1]"""

        y_low = 0
        y_high = 1

        ac = np.clip(action, action_low, action_high)
        return ((y_high - y_low) * (ac - action_low) / (action_high - action_low)) + y_low
        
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
        self.y = self.action_to_control_signal(action, self.action_bounds[0], self.action_bounds[1])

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

            #Penalize for any freq greater than cuttoff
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
            # Penalize all frequencies greater than 1
            for i in range(len(f)):
                if f[i] > 1:
                    index = i
                    break
            prod = f * amp


            penalty += np.sum(prod[index:])
        return -penalty

    def overshoot(self):
        overshot = ((np.abs(self.imu_angular_velocity_rpy) > (np.abs(self.omega_target)) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))
        return overshot

        #overshot_amount_rpy = (np.abs(self.imu_angular_velocity_rpy) - np.abs(self.omega_target)) * overshot
        #assert (overshot_amount_rpy >= 0).all()
        #return overshot_amount_rpy
        
    def compute_reward(self):
        reward = 0

        error_band = np.maximum(
                                            np.abs(self.omega_target) * 0.1,
                                            np.array([5, 5, 5])
        ) 
        lapse = self.sim_time - self.begin_command_time
        assert(lapse >= 0)
        if (self.true_error <= error_band).all() and (self.velocity_final_deadline >= lapse).all():
            reward  += (np.amax(self.y))

        #reward -= (10000 * np.amax(self.y))
        #reward -= (1e6 * np.sum(self.action > np.ones(4)))
        #reward -= (1e6 * np.sum(self.action < -np.ones(4)))

        if self.GOAL == self.GOAL_TARGET:
            reward -= np.sum(np.power(self.true_error, 2))

            if self.sim_time >= self.next_command_time: # Issue new command
            # Must get the number consecutively
                self.target_reached_counter = (self.target_reached_counter * self.target_reached.all()) + self.target_reached.all()

                reward += (1 * self.oscillation_penalty())
                reward += (1 * self.oscillation_u_penalty())

            if self.target_reached_counter >= self.target_reached_goal:
                #print ("=====================================================")
                #print (" Reached target goal after {} commands".format(self.command_counter))
                #print ("=====================================================")
                pass

                #self.GOAL = self.GOAL_RATE_OSCILLATION

        elif self.GOAL == self.GOAL_RATE_OSCILLATION:
            if self.sim_time >= self.next_command_time: # Issue new command
                if len(self.step_rates) > 0:
                    reward += (1 * self.oscillation_penalty())
                    reward -= np.sum(np.power(self.true_error, 2))
        return reward 

    def damping_ratio(self):
        pass
    def half_quadratic_gain(self, fl, fu, fp):

        a = 4 * np.power((fu - fl)/fp, 2)
        b = np.power((fu - fl)/fp, 4)
        c = 0.5 - np.sqrt(np.power(4 + a - b, -1))

        return np.sqrt(c)

    def compute_reward2(self):
        epsilon = 1
        alpha = 100  # If this is too high then it will overpower error penalty
        beta = 0.5
        r = 0

        #r -= np.sum(np.power(self.overshoot(), 3))

        # Min = 1 Max = inf 
        # Error band = 25
        lapse = self.sim_time - self.begin_command_time
        """
        weights = np.ones(3)
        assert(lapse >= 0)
        for i in range(3):
            if self.velocity_final_deadline[i] >= lapse: 
                weights[i] = lapse / self.velocity_final_deadline[i]
        """
        delay_error = np.zeros(3)
        overshoot = self.overshoot()
        for i in range(3):
            if overshoot[i]:
                delay_error[i] = np.absolute(np.power(self.true_error[i], 3))
            elif self.velocity_final_deadline[i] < lapse: 
                delay_error[i] = np.power(self.true_error[i], 2)

        err = np.sum(delay_error)

        #err = np.sum(np.abs(self.true_error) * weights)
        #err_scale = np.power(self.omega_bounds[1],2) * 3
        #err = np.clip(err/err_scale, 0, 1)
        rate_penalty = epsilon * err
        r -= rate_penalty 

        self.dbg["rate_penalty"] = rate_penalty


        self.target_reached |= self.is_target_reached()

        output_penalty = (100 * np.amax(self.y))
        r -= output_penalty
        self.dbg["output_penalty"] = output_penalty

        # Change 3
        # we can make the conditoin for effort
        # not in band because this tells us we still 
        # have the power to reach the target so the agent
        # will be rewarded more than if in band which is hard during training
        #
        # Needs to be a reward to reward the agent to getting to the target
        # and not a penalty
        #
        #if self.target_reached.all():
        #    # Bonus for decreasing effort
        #    effort = np.average(self.y)
        #    dbg["effort_bonus"] = effort
        #    r +=  alpha * (1 - effort)

        # If in band get a larger reward for stable output
        # Has to be inband because we dont want a large reward 
        # to overpower the error penalty

        """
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
        """



        # Non-zero command, at least 2 motors should be on
        """
        if (self.omega_target != np.zeros(3)).any():
            num_motors_at_zero = np.sum(self.y == np.zeros(4))
            if (num_motors_at_zero > 2):
                zero_penalty= 10000 * (num_motors_at_zero-2)
                dbg["y_zero_penalty"] = zero_penalty 
                r -= zero_penalty
        """
        # This should never happen, it would only mean sp=0 and full throttle
        # Dont oversaturate ever
        
        #saturation_penalty = 10000 * np.sum(self.y == np.ones(4)))
        #dbg["saturation_penalty"] = saturation_penalty
        #r-= saturation_penalty


        #if (self.omega_target == np.zeros(3)).all():
        #    r -= 10 * np.sum(self.pwm_output)


        return r

    def sample_target(self):
        """ Sample a random angular velocity """
        if not self.np_random:
            seed = int(time.time()* 1e6) 
            self.seed(seed)
        #delta = np.random.randint(0, self.max_command_change, size=3) * np.random.choice([-1, 1], 3)
        # Make sure we dont exceed these thresholds
        # Beta is [0-1] scale to [-1, 1]
        return np.round((self.np_random.beta(2,2, size=3)-0.5)* 2 * self.omega_bounds[1])
        #return np.clip(self.omega_target + delta, self.omega_bounds[0], self.omega_bounds[1])


    def state(self):
        """ Get the current state """
        state = self.obs.copy()
        # 0..2 angular velocity
        state[:3] -= self.omega_target
        # Acceleration
        
        # Orientation [-1, 1]

        # Motor Velocity [0 , max rpm]

        #XXX Testing Tensorforce on limited state 
        #return np.clip(state[:3]/self.omega_bounds[1], -1, 1)

        return state 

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

