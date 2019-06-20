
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
                 num_inputs = 6,
                 max_sim_time = 30,
                 max_training_steps = 10e6,
                state_fn = None
                 ): 
        super().__init__(
            aircraft_config = aircraft_config,
            action_bounds = action_bounds,
            num_inputs = num_inputs,
            max_sim_time = max_sim_time,
            state_fn = state_fn
        )
        self.max_training_steps = max_training_steps
        self.command_start_time = 0
        self.target_reached = np.array([False, False, False])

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

        oversaturation_coef = 100#**2
        y_diff = np.abs(self.y - self.last_y)
        y_coef = 1e3
        y_diff_coef = step_time/1
        
        y_min_reward = 0

        #if np.linalg.norm(self.true_error) <= threshold:
        #    y_min_reward = (1e3 * (1 - np.max(self.y))) ** 2

        oscil = -y_diff_coef * ((1e2 * np.max(y_diff)) ** 2)
        #oscil = -step_time/100 * ((1e3 * np.max(y_diff)) ** 2)
        
        #print ("t=", self.sim_time, " r=", oscil, " diff=", y_diff)
        return np.sum([

            #y_min_reward,
            -np.sum(np.abs(self.true_error)**2),# * step_time,
            #-np.sum(self.true_error**2),
            -oversaturation_coef * np.sum(self.oversaturation()),
            oscil,
            #-y_coef * np.max(self.y),
        ])
    def compute_reward2(self):
        self.ts.append(self.sim_time-self.command_start_time)
        #XXX Have this scaled to the current omega
        #scaled_abs_e_rpy = np.minimum(np.abs(self.true_error) / np.array([self.max_rate] * 3), np.ones(3)) 
        scaled_abs_e_rpy = np.abs(self.true_error) / np.array([self.max_rate] * 3)
        #d = np.abs(self.omega_target - self.last_omega_target)
        #scaled_abs_e_rpy = np.minimum(np.abs(self.measured_error) / d, np.ones(3)) 
        self.es.append(scaled_abs_e_rpy)

        last_two_outputs = self.output_history[-2:]
        y_diff = np.abs(np.diff(last_two_outputs, axis=0))
        thr_diff = np.abs(self.throttle[0] - self.last_throttle[0])

        N = len(self.es)
        e = np.array(self.es)
        e_r = e[:,0]
        e_p = e[:,1]
        e_y = e[:,2]

        ave_mse = np.average([
            self.mse(e_r, N),
            self.mse(e_p, N),
            self.mse(e_y, N)])
        max_mse = self.mse(np.ones(N), N)

        ave_itae = np.average([
            self.itae(self.ts, e_r),
            self.itae(self.ts, e_p),
            self.itae(self.ts, e_y),
        ])
        max_itae = self.itae(self.ts, np.ones(N))

        ave_iae = np.average([
            self.iae(e_r),
            self.iae(e_p),
            self.iae(e_y),
        ])
        max_iae = self.iae(np.ones(N))

        ave_ise = np.average([
            self.ise(e_r),
            self.ise(e_p),
            self.ise(e_y),
        ])
        max_ise = self.ise(np.ones(N)) 

        ave_itse = np.average([
            self.itse(self.ts, e_r),
            self.itse(self.ts, e_p),
            self.itse(self.ts, e_y),
        ])
        max_itse = self.itse(self.ts, np.ones(N))

        """
        # positive forces are pulling at the ball joint
        max_force = 4 * 7 
        force_penalty = 0
        for f in self.force:
            if f > 0:
                force_penalty += min(f/max_force, 1) # Max ~4 x 7N?

        threshold = np.maximum(
            np.abs(self.omega_target) * 0.1,
            np.array([5, 5, 5])
        ) 
        output = 0
        if (np.abs(self.true_error) < threshold).all():
            ratio = np.average(np.abs(self.true_error)/threshold)
            output = (1 - np.average(self.y)) * (1-ratio) 

        """


        min_rise_time = 0.3
        rise_steps = min_rise_time//self.stepsize
        step_time =  (self.sim_time-self.command_start_time) 
        if step_time < min_rise_time:
            time_scale = step_time/min_rise_time
        else:
            time_scale = 1

        time_scale = 1
        e_coef = 1 * time_scale
        y_coef = 50**2 * 3 * time_scale
        if (self.omega_target == np.zeros(3)).all():
            y_coef = self.max_rate**2  * time_scale
            #y_coef = 100**2  * time_scale

        y_delta_coef = 10**2 * time_scale


        oversaturation_coef = 1000**2
        #T_coef = 10**2 
        r = np.array([
            #scale * -ave_mse,
            #scale * -ave_itae,
            #scale * -ave_iae,
            #scale * -ave_ise,
            #scale * -ave_itse,
            -e_coef * np.sum(self.true_error**2),
            #-e_coef * np.sum(np.abs(self.true_error)),
            #T_coef * (1 - self.throttle[0]),
        
            #-y_coef * np.average(self.y),
            #-y_coef * np.average(np.minimum(self.esc_motor_angular_velocity/self.max_rpm, np.ones(4))),
            -oversaturation_coef * np.sum(self.oversaturation()),
            #-y_delta_coef * np.sum(y_diff), # Max -1
           # -thr_diff
        ])
        #self.dbg = {"r": r, "throttle": self.throttle[0]}
        #print ("T=", self.sim_time, " R=", r)
        return  np.sum(r) 

        #return -np.sum(np.power(self.true_error, 2))

        #return -np.linalg.norm(err_rad)

    def compute_reward2(self):
        err_rad = np.array(list(map(math.radians, self.true_error)))
        return -np.sum(np.abs(err_rad))

    def compute_reward3(self):
        # XXX squaring fraction may cause problems?
        #err_rad = np.array(list(map(math.radians, self.true_error)))
        beta = np.power(1, 2)
        return np.sum([
            -np.sum(np.power(self.true_error, 2)),
            -beta * np.average(self.y)
        ])

    def oversaturation(self):
        """ Return amount over 1 output by the NN/agent"""
        return np.maximum(np.abs(self.action) - np.ones(4), np.zeros(4))

    def overshoot(self):
        overshot = ((np.abs(self.imu_angular_velocity_rpy) > (np.abs(self.omega_target)) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))
        return overshot

    def reset(self):
        self.command_start_time = 0
        self.target_reached = np.array([False, False, False])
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


