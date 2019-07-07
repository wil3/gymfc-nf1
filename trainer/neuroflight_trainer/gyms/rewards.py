
import numpy as np
from neuroflight_trainer.gyms.base import BaseEnv
import math

class RewardEnv(BaseEnv):
    """
    Collection of performance metrics
    """
    def __init__(self,  
                 aircraft_config=None,
                 action_bounds = [0, 1],
                 max_sim_time = 30,
                 max_training_steps = 10e6,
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
        self.max_training_steps = max_training_steps
        self.command_start_time = 0
        self.target_reached = np.array([False, False, False])
        self.episode_errors = []
        self.min_episode_errors = np.array([np.inf]*3)

    def mse(self, e, n):
        return np.sum(np.power(e, 2))/n

    def itae(self, t, e):
        return np.sum(t * np.abs(e))

    def iae(self, e):
        return np.sum(np.abs(e))

    def ise(self, e):
        return np.sum(np.power(e, 2))

    def itse(self, t, e):
        return np.sum(t * np.power(e, 2))

    def is_target_reached(self):
        threshold = np.maximum(
                                            np.abs(self.omega_target) * 0.1,
                                            np.array([5, 5, 5])
        ) 
        return ((np.abs(self.imu_angular_velocity_rpy) >= (np.abs(self.omega_target) - threshold) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))

    def compute_reward(self):
        self.episode_errors.append(self.true_error)
        if self.sim_time >= self.max_sim_time:#done
            ave_ep_error = np.average(self.episode_errors, axis=0)
            if (ave_ep_error < self.min_episode_errors).all(): 
                self.min_episode_errors = ave_ep_error.copy()

        step_time =  (self.sim_time-self.command_start_time) 
        min_ac = 0
        min_y = 0

        delay = 0.3 #0.25
        """
        if (self.omega_target == np.zeros(3)).all():
            # At rpy=0, this can go to zero because
            # we have the min throttle that should keep it 
            # balancedkk
            if np.max(self.y) > 0.1:
                min_y = -1e6 *  np.max(self.y) * (step_time > delay)# * step_time
            else:
                min_y = -10 * np.max(self.y) * (step_time > delay)
        """

        min_y_reward = 0
        #if step_time > delay:
        error_band = 10
        coeff = 1e9
        scale = 0.2
        if (self.true_error <= error_band).all():
            if (self.omega_target == np.zeros(3)).all():
                if np.max(self.y) < 0.2:
                    # scale this by the error so you get more points closer to the target
                    #min_y_reward = coeff * (1 - np.average(self.y)**scale) * (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))
                    min_y_reward = coeff * (1 - np.max(self.y)**scale) * (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))


        
        #d_y = -1e3 * np.max(np.abs(self.y - self.last_y)) * (step_time > delay)
        rewards = [
            min_y_reward,
            #min_y,
            #d_y,
            # reduce error
            -np.sum(np.abs(self.true_error)**2) * (step_time > delay),# * step_time,
            # things that should never happen
            # Need this or it wont train
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]
        return np.sum(rewards)

    def compute_reward2(self):

        step_time =  (self.sim_time-self.command_start_time) 
        #decay = 1 - self.iteration/self.max_training_steps
        #max_percent_threhold = 0.1
        #static_threshold = max(10 * decay, 1)
        #threshold = max(np.linalg.norm(self.omega_target) * max_percent_threhold * decay, np.linalg.norm([static_threshold]*3))
        decay = 1 - self.iteration/self.max_training_steps
        max_percent_threhold = 0.1
        static_threshold = max(10 * decay, 1)
        threshold = max(np.linalg.norm(self.omega_target) * max_percent_threhold * decay, np.linalg.norm([static_threshold]*3))

        y_min_reward = 0
        if np.linalg.norm(self.true_error) <= threshold:
            #XXX The idea behind the threshold assumes it pushes the agent to want to stay continually 
            #in the band. However during early training if crossing this region 
            #randomly or with a low freqency, if the horizon isnt large enough to capture this future event
            #in the case of low frequency then is it actually harmful?
            y_min_reward =  (1e3 * (1 - np.average(self.y))) ** 2

        oversaturation_coef = 10e3**2
        y_diff = np.abs(self.y - self.last_y)
        y_coef = 1e3
        y_diff_coef = 1#step_time/1
        
        y_min_reward = 0

        #if np.linalg.norm(self.true_error) <= threshold:
        #    y_min_reward = (1e3 * (1 - np.max(self.y))) ** 2

        oscil = -y_diff_coef * ((1e3 * np.max(y_diff)) ** 2)
        #oscil = -step_time/100 * ((1e3 * np.max(y_diff)) ** 2)
        
        #print ("t=", self.sim_time, " r=", oscil, " diff=", y_diff)

        return np.sum([
            self.doing_nothing_penalty(),
            -np.sum(np.abs(self.true_error)**2),
            -10 * np.average(self.y),
            -oversaturation_coef * np.sum(self.oversaturation_high()),
            oscil,
        ])
    def doing_nothing_penalty(self):
        penalty =0 
        # No control signal being used

    
        step_time =  (self.sim_time-self.command_start_time) 
    
        # If new command and the output has not changed penalize
        if not (self.last_omega_target == self.omega_target).all():
            # if there is a new command and the agent
            # never changes the output then penalize
            if step_time > self.stepsize*2: 
                if (self.last_command_y == self.y).all() and not self.command_did_change: 
                    penalty -= 1e9 
                else:
                    self.command_did_change = True


        # These always apply
        if np.sum(self.y == 0) > 2 and not (self.omega_target == np.zeros(3)).all():
            penalty -= 1e9 
        # All high, should only happen on a punch out, not for attitude control
        if (self.y == 1).all():
            penalty -= 1e9
        return penalty

    def doing_nothing_penalty2(self):
        penalty =0 
        # No control signal being used
        if np.sum(self.y == 0) > 2 and not (self.omega_target == np.zeros(3)).all():
            penalty -= 1e9 
        # All high, should only happen on a punch out, not for attitude control
        if (self.y == 1).all():
            penalty -= 1e9
        return penalty

    def oversaturation(self):
        """ Return amount over 1 output by the NN/agent"""
        return np.maximum(np.abs(self.action) - np.ones(4), np.zeros(4))

    def oversaturation_high(self):
        """ Return amount over 1 output by the NN/agent"""
        ac = np.maximum(self.action, np.zeros(4))
        return np.maximum(ac - np.ones(4), np.zeros(4))

    def overshoot(self, amount_over=np.zeros(3)):

        """ Return boolean array size 3 for roll pitch yaw indicating if overshoot """
        overshot = ((np.abs(self.imu_angular_velocity_rpy) + amount_over > (np.abs(self.omega_target)) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))
        return overshot

    def reset(self):
        self.command_start_time = 0
        self.target_reached = np.array([False, False, False])
        self.episode_errors = []
        return super().reset()

    def oscillation_u_penalty(self):
        signal = np.array(self.command_ys)# * 1000.0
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
            """
            i = np.argmax(prod)
            #print (" Motor f=", f[i], " A=", amp[i])

            #Penalize for any freq greater than cuttoff
            f_cutoff = 1
            index = 0
            for i in range(len(f)):
                if f[i] > f_cutoff:
                    index = i
                    break
            """
            penalty += np.sum(prod)
        return -penalty


