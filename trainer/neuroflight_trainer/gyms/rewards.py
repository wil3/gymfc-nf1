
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

        self.episode_counter = 0

        self.y_at_zero = []
        self.ave_zero_y = np.ones(4)

        self.stage = 0
        self.message_once = False
        self.show_stage2_message = False
        self.ep_rewards = []
        self.ep_inband_counter = 0 

        self.ys = []
        self.es = []

        self.step_rise_reached = False

        self.prev_shaping = None

    def is_target_reached(self):
        threshold = np.maximum(
                                            np.abs(self.omega_target) * 0.1,
                                            np.array([5, 5, 5])
        ) 
        return ((np.abs(self.imu_angular_velocity_rpy) >= (np.abs(self.omega_target) - threshold) ) &
            (np.sign(self.imu_angular_velocity_rpy) == np.sign(self.omega_target)))

    def compute_reward(self):
        ts = 64 
        e_penalty = 0
        if self.command_counter == 0: # start of new command
            self.ys = []

        if self.command_counter > ts:
            self.ys.append(self.y)

        y_amplitude = 0
        if len(self.ys) > 0:
            y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0)) * (self.command_counter > ts)

       # if self.command_counter > ts:
        shaping = \
            -np.sum(self.true_error**2)
        
            #-100 * np.sum(np.abs(self.measured_error - self.last_measured_error))
        if self.prev_shaping is not None:
            e_penalty = shaping - self.prev_shaping
        self.prev_shaping = shaping
        #e_penalty = -np.sum(self.true_error**2)#\
           # -100 * np.sum(np.abs(self.measured_error - self.last_measured_error))


        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([5]*3)) 
        inband = (np.abs(self.true_error)<=threshold).all()# * (20 + np.mean(threshold -  np.abs(self.true_error)))

        min_y_reward = 0
        
        #if self.command_counter > ts: # start of new command
        min_y = 0.12 #~should be about 15%
        max_min_y_reward = 1000
        if np.average(self.y) < min_y: # You get a max of 900
            min_y_reward = max_min_y_reward*(1-min_y) * inband
        else:
            min_y_reward = max_min_y_reward * (1 - np.average(self.y)) * inband 

        rewards = [
            # settling time
            -1000 * np.max(np.abs(self.y - self.last_y)),# * (self.command_counter > ts),
            #-100 * y_amplitude,
            #-10 * np.average(self.y),
            #overshoot_penalty,
            min_y_reward,
            e_penalty,
            #
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #print ("t=", self.sim_time, " r=", rewards)
        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            p_inband = 100*(self.ep_inband_counter/len(self.ep_rewards))
            print ("Ep= ", self.ep_counter, " % inband={:.5}".format(p_inband), " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)

    def compute_reward_shaping2(self):
        y_amplitude_reward = 0
        max_diff_reward = 0
        min_y_reward = 0
        delay = 5 
        coeff = 12
        max_allowed_diff = 0.1
        max_allowed_amplitude = 0.4

        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []
        """
        max_size = 256
        if len(self.ys) < max_size:
            self.ys.append(self.y)
        else:
            self.ys.pop(0) # remove the oldest
            self.ys.append(self.y)
        """

        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([10]*3)) 
        self.ep_inband_counter += (np.abs(self.true_error) <= threshold).all()
        self.es.append(np.abs(self.true_error))

        if self.command_counter > 300:
            self.ys.append(self.y)
            percent_steps_inband = 1
            if len(self.es) > 1:
                steps_in_band = np.sum((self.es <= threshold).all(axis=1))
                percent_steps_inband = steps_in_band/len(self.es)

            if len(self.ys) > 1:
                y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))
                if y_amplitude <= max_allowed_amplitude:
                    y_amplitude_reward = 2**(coeff * (max_allowed_amplitude - 
                                                      y_amplitude)/max_allowed_amplitude) * percent_steps_inband

                max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
                if max_diff <= max_allowed_diff:
                    max_diff_reward =    2**(coeff * (max_allowed_diff - 
                                                      max_diff)/max_allowed_diff) * percent_steps_inband
                
                coeff = 14 
                min_y_reward = 2**(coeff *  (1 - np.average(self.ys))) * percent_steps_inband
                
        # Because we delay error, an agent can overshoot without penalty
        # add this to make sure they dont do it
        #overshoot_penalty = -1e6 * np.sum(self.overshoot(threshold) * np.abs(self.true_error)) * (self.command_counter <= delay)

        e_penalty = 0 

        shaping = \
            -np.sum(self.true_error**2)\
            -100 * np.sum(np.abs(self.measured_error - self.last_measured_error))
        if self.prev_shaping is not None:
            e_penalty = shaping - self.prev_shaping
        self.prev_shaping = shaping
        """
        e_penalty = shaping
        """
        #min_y_reward = 0
        min_y_reward += 10 * (1 - np.average(self.y))

        rewards = [
            max_diff_reward,
            y_amplitude_reward,
            #-10 * np.average(self.y),
            min_y_reward,
            #overshoot_penalty,
            e_penalty,
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #print ("t=", self.sim_time, " r=", rewards)
        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            p_inband = 100*(self.ep_inband_counter/len(self.ep_rewards))
            print ("Ep= ", self.ep_counter, " % inband={:.5}".format(p_inband), " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)





    #def near_target(self):
    #    np.abs(self.omega_target) * percent_near
    def compute_reward_sliding(self):
        y_amplitude_reward = 0
        max_diff_reward = 0
        min_y_reward = 0
        delay = 5 
        coeff = 12
        max_allowed_diff = 0.2
        max_allowed_amplitude = 0.5

        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []
            #self.step_rise_reached = False
        max_size = 128
        if len(self.ys) < max_size:
            self.ys.append(self.y)
        else:
            self.ys.pop(0) # remove the oldest
            self.ys.append(self.y)

        #rising = np.maximum(np.abs(self.omega_target) * 0.37, np.array([20]*3)) 
        #if (np.abs(self.true_error) <= rising).all():
            # Start collecting ys to analyze at the end
        #    self.step_rise_reached = True


        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([10]*3)) 


        self.ep_inband_counter += (np.abs(self.true_error) <= threshold).all()

        self.es.append(np.abs(self.true_error))

        percent_steps_inband = 1
        if len(self.es) > 1:
            steps_in_band = np.sum((self.es <= threshold).all(axis=1))
            percent_steps_inband = steps_in_band/len(self.es)

        if len(self.ys) > 1:
            y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))
            if y_amplitude <= max_allowed_amplitude:
                y_amplitude_reward = 2**(coeff * (max_allowed_amplitude - y_amplitude)/max_allowed_amplitude) * percent_steps_inband

            max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
            if max_diff <= max_allowed_diff:
                max_diff_reward =    2**(coeff * (max_allowed_diff - max_diff)/max_allowed_diff) * percent_steps_inband
            
            coeff = 14 
            min_y_reward = 2**(coeff *  (1 - np.average(self.ys))) * percent_steps_inband
            
        # Because we delay error, an agent can overshoot without penalty
        # add this to make sure they dont do it
        #overshoot_penalty = -1e6 * np.sum(self.overshoot(threshold) * np.abs(self.true_error)) * (self.command_counter <= delay)

        e_penalty = -np.sum(self.true_error**2)#* (self.command_counter > delay)

        # Try and reduce initial pulse
        
        """
        if (self.omega_target == np.zeros(3)).all():
            if (self.y < 0.2).all():
                min_y_reward += 2**(14 * (0.2 - np.average(self.y)))
        else:
            min_y_reward += 1000 * (1 - np.average(self.y))
        """
        min_y_reward += 10 * (1 - np.average(self.y))

        rewards = [
            max_diff_reward,
            y_amplitude_reward,
            min_y_reward,

            #overshoot_penalty,
            e_penalty,
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #if self.sim_time < 2:
        #    print ("t=", self.sim_time, " ", rewards)

        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            p_inband = 100*(self.ep_inband_counter/len(self.ep_rewards))
            print ("Ep= ", self.ep_counter, " % inband={:.5}".format(p_inband), " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)

    def compute_reward_shaping(self):
        #-np.linalg.norm(self.true_error)

        reward = 0

        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []

        rising = np.maximum(np.abs(self.omega_target) * 0.37, np.array([20]*3)) 
        self.ys.append(self.y)

        if self.command_counter > 300:

            self.es.append(np.abs(self.true_error))
            shaping = \
                -np.sum(self.true_error**2)
                #-np.linalg.norm(self.true_error)
                #-np.sum(np.abs(self.true_error))
            #            (np.sum(np.abs(self.last_true_error) - np.abs(self.true_error)))


            if self.prev_shaping is not None:
                reward = shaping - self.prev_shaping
            self.prev_shaping = shaping

        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([10]*3)) 


        coeff = 12
        max_allowed_amplitude = 1
        max_allowed_diff = 1
        if len(self.ys) > 1:
            #steps_in_band = np.sum((self.es <= threshold).all(axis=1))
            #percent_steps_inband = steps_in_band/len(self.es)
            inband = (np.abs(self.true_error) <= threshold).all()

            rising_threshold = (np.abs(self.true_error) <= rising).all()
            y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))
            reward += 2**(coeff * (max_allowed_amplitude - y_amplitude)/max_allowed_amplitude) * rising_threshold 

            max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
            reward += 2**(coeff * (max_allowed_diff - max_diff)/max_allowed_diff) * rising_threshold

            #If within bounds give positive reward
            reward += 100 * (1 - np.average(self.ys)) *  inband 

        #if self.command_counter <= 300:
        #    reward += 100*(1- np.average(self.y))

        reward += self.doing_nothing_penalty(penalty=1e9)
        reward += -1e6 * np.sum(self.oversaturation_high())

        # Ep summary
        self.ep_inband_counter += (np.abs(self.true_error) <= threshold).all()
        self.episode_errors.append(np.abs(self.true_error))
        #self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            #ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            p_inband = 100*(self.ep_inband_counter/len(self.episode_errors))
            print ("Ep= ", self.ep_counter, " % inband={:.5}".format(p_inband), " E %=", ave_ep_error)
                   #, " R=", ave_r)

        return reward

    def compute_rewardB(self):
        y_amplitude_reward = 0
        max_diff_reward = 0
        min_y_reward = 0
        delay = 300 
        coeff = 12
        max_allowed_diff = 0.1
        max_allowed_amplitude = 0.4

        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []


        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([10]*3)) 

        if self.command_counter > delay:
            self.ep_inband_counter += (np.abs(self.true_error) <= threshold).all()

            self.es.append(np.abs(self.true_error))
            self.ys.append(self.y)

            percent_steps_inband = 1
            if len(self.es) > 1:
                steps_in_band = np.sum((self.es <= threshold).all(axis=1))
                percent_steps_inband = steps_in_band/len(self.es)

            if len(self.ys) > 1:
                y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))
                if y_amplitude <= max_allowed_amplitude:
                    y_amplitude_reward = 2**(coeff * (max_allowed_amplitude - y_amplitude)/max_allowed_amplitude) * percent_steps_inband

                max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
                if max_diff <= max_allowed_diff:
                    max_diff_reward =    2**(coeff * (max_allowed_diff - max_diff)/max_allowed_diff) * percent_steps_inband
                min_y_reward = 2**(coeff *  (1 - np.average(self.ys))) * percent_steps_inband

        e_penalty = -np.sum(self.true_error**2)#* (self.command_counter > delay)

        # Try and reduce initial pulse
        min_y_reward += 10 * (1 - np.average(self.y))
        rewards = [
            #max_diff_reward,
            #y_amplitude_reward,
            #min_y_reward,

            e_penalty,
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            p_inband = 100*(self.ep_inband_counter/len(self.ep_rewards))
            print ("Ep= ", self.ep_counter, " % inband={:.5}".format(p_inband), " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)







    def compute_reward_penalties(self):
        y_amplitude_reward = 0
        max_diff_reward = 0
        min_y_reward = 0

        delay = 10 
        scale = 0.2

        if self.command_counter == 0: # start of new command
            self.ys = []

        if self.command_counter > delay: # start of new command
            self.ys.append(self.y)

        if len(self.ys) > 1:
            max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
            max_diff_reward =  -100 * max_diff
            min_y_reward = -10 * np.average(self.ys)


        e_penalty = -np.sum(self.true_error**2)#* (step_time > delay)

        rewards = [
            max_diff_reward,
            #y_amplitude_reward,
            min_y_reward,

            e_penalty,
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #if self.sim_time < 2:
        #    print ("t=", self.sim_time, " ", rewards)

        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            print ("Ep ", self.ep_counter, " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)

    def compute_reward_delayed_till_end(self):
        y_amplitude_reward = 0
        max_diff_reward = 0
        min_y_reward = 0

        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []


        #threshold = np.maximum(np.abs(self.omega_target) * 0.37, np.array([37]*3)) 
        threshold = np.maximum(np.abs(self.omega_target) * 0.1, np.array([10]*3)) 

        if self.command_counter == 300: # 0.3 seconds
            self.es.append(np.abs(self.true_error))

        self.ys.append(self.y)

        delay = 64
        scale = 0.2
        if self.sim_time > self.next_pulse_time: # end of step
            steps_in_band = np.sum((self.es < threshold).all(axis=1))
            percent_steps_inband = steps_in_band/len(self.es)
            if len(self.ys) > 1:
                max_diff = np.max(np.abs(np.diff(self.ys[delay:], axis=0)))
                y_amplitude = np.max(np.max(self.ys[delay:], axis=0) - np.min(self.ys, axis=0))

                coeff = 1e4
                max_diff_reward = coeff * (1 - max_diff**scale) * percent_steps_inband
                y_amplitude_reward = coeff *  (1 - y_amplitude**scale) * percent_steps_inband
                min_y_reward = coeff *  (1 - np.average(self.ys)**scale) * percent_steps_inband

                #if percent_steps_inband > 0:
                #    print ("t=", self.sim_time, " %", percent_steps_inband, " diff=", max_diff_reward, " A=", y_amplitude_reward, " min=", min_y_reward)

        e_penalty = -np.sum(self.true_error**2)#* (step_time > delay)

        rewards = [
            max_diff_reward,
            #y_amplitude_reward,
            min_y_reward,

            e_penalty,
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #if self.sim_time < 2:
        #    print ("t=", self.sim_time, " ", rewards)

        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            print ("Ep= ", self.ep_counter, " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)


    def compute_rewardX(self):
        y_diff_reward = 0
        max_allowed_diff = 0.4
        scale = 0.2
        delay = 0.3 #0.25
        min_y_reward = 0

        step_time =  (self.sim_time-self.command_start_time) 
        #y_diff = np.abs(self.y - self.last_y)
        #max_diff = np.max(y_diff)
        threshold = np.maximum(
                                            np.abs(self.omega_target) * 0.37,
                                            np.array([10]*3)
        ) 

        """
        e_scale = 1
        #if self.version == 2:
        if (step_time > delay):
            e_scale =  np.average(1 - (np.abs(self.true_error) / np.abs(threshold)))
        """

        #if self.command_counter % 64 == 0:
        #    if (np.abs(self.true_error) <= threshold).all():
        if self.command_counter == 0: # start of new command
            self.ys = []
            self.es = []
            self.step_rise_reached = False

        if (np.abs(self.true_error) <= threshold).all():
            # Start collecting ys to analyze at the end
            self.step_rise_reached = True

        if self.step_rise_reached:
            self.ys.append(self.y)
            self.es.append(self.true_error)

        y_amplitude_reward = 0
        max_diff_reward = 0

        if self.sim_time > self.next_pulse_time: # end of step
            if self.step_rise_reached:

                
                if len(self.es) > 1 and len(self.ys) > 1:
                    e_scale =  1/np.average(np.abs(self.es))

                    # Big reward at the end
                    # we want these to go to 0
                    max_diff = np.max(np.abs(np.diff(self.ys, axis=0)))
                    y_amplitude = np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))

                    max_allowed_diff = 0.1
                    #if max_diff < max_allowed_diff:
                    max_diff_reward = 2**((1 - max_diff) * 32) * e_scale
                        #print ("t=", self.sim_time, " ", max_diff_reward)

                    max_allowed_amplitude = 0.4
                    #if y_amplitude < max_allowed_amplitude:
                    y_amplitude_reward = 2**((1 - y_amplitude) * 32) * e_scale
                        #print ("t=", self.sim_time, " ", y_amplitude_reward)

                    #if self.version == 2:
                    min_y_reward = 2**((1 - np.average(self.ys))*32) * e_scale

        """
        max_size = 128 
        if (np.abs(self.true_error) <= threshold).all():
            if len(self.ys) < max_size:
                self.ys.append(self.y)
            else:
                self.ys.pop(0) # remove the oldest
                self.ys.append(self.y)

            if len(self.ys) > 1:
                ## TODO scale dont have linear
                max_diff =  1e6/2 * (1 - np.max(np.abs(np.diff(self.ys, axis=0)))) * e_scale
                y_amplitude = 1e6/2 * (1 -  np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))) * e_scale
        """

        """
            y_amplitude = 0
            max_diff = 0
            if self.command_counter > 2: 
                max_diff = -1e4 * np.max(np.abs(np.diff(self.ys, axis=0)))
                y_amplitude = -1e4 * np.max(np.max(self.ys, axis=0) - np.min(self.ys, axis=0))
        """
            
        """
            if max_diff <= max_allowed_diff:
                #TODO change to step waves
                if (np.abs(self.true_error) <= threshold).all():
                    #e_scale = (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))
                    y_diff_reward = 1e6 * (max_allowed_diff**scale - max_diff**scale)# * e_scale
        """

        
        #if (self.omega_target == np.zeros(3)).all():
        #    if np.average(self.y) < 0.15:
        #        min_y_reward += 1e6 * (0.15 - np.average(self.y))
        #else:

        """
        if self.version == 1:
            if (np.abs(self.true_error) <= threshold).all():
                # max 67,108,864
                min_y_reward += 2**((1 - np.average(self.y))*25) * e_scale
        if self.version == 1:
            if (self.omega_target == np.zeros(3)).all():
                y_zero = 0.15
                if (self.y > y_zero).any():
                    min_y_reward = -1e10 * np.sum(self.y)

            else:
                min_y_reward = -np.sum(self.y) 
        else:
            if (np.abs(self.true_error) <= threshold).all():
                if (self.omega_target == np.zeros(3)).all():
                    y_zero = 0.25
                    if (self.y <= y_zero).all():
                        min_y_reward += 1e6 * (y_zero - np.average(self.y)) * e_scale
        """
        """
            if self.version == 3:
                if (self.omega_target == np.zeros(3)).all():
                    if np.average(self.y) <= 0.15:
                        min_y_reward += 1e6 * (0.15 - np.average(self.y))
        """


        #e_penalty = 0
        #if self.version == 2:
        #    e_penalty = -np.sum(np.abs(self.true_error)**2)
        #else:

        e_penalty = -np.sum(np.abs(self.true_error)**2)#* (step_time > delay)

        rewards = [
            max_diff_reward,
            y_amplitude_reward,
            #y_diff_reward,
            min_y_reward,
            #min_y,
            #d_y,
            # reduce error
            # TODO does delaying this matter or help?
            e_penalty, #* (step_time > delay),# * step_time,
            # things that should never happen
            # Need this or it wont train
            -1e9 * np.sum(self.oversaturation_high()),
            self.doing_nothing_penalty(),
        ]

        #if self.sim_time < 2:
        #    print ("t=", self.sim_time, " ", rewards)

        # Ep summary
        self.episode_errors.append(np.abs(self.true_error))
        self.ep_rewards.append(rewards)
        if self.sim_time >= self.max_sim_time:#done
            ave_r = np.average(self.ep_rewards, axis=0)
            ave_ep_error = np.average(self.episode_errors, axis=0)
            print ("Ep ", self.ep_counter, " MAE=", ave_ep_error, " R=", ave_r)

        return np.sum(rewards)

    def compute_reward_stages(self):
        self.episode_errors.append(np.abs(self.true_error))
        if self.sim_time >= self.max_sim_time:#done
            ave_ep_error = np.average(self.episode_errors, axis=0)
            print ("Ep MAE=", ave_ep_error)
            if (ave_ep_error < self.min_episode_errors).all(): 
                self.min_episode_errors = ave_ep_error.copy()

            if (np.average(self.y_at_zero, axis=0) <= 0.1).all():
                self.stage = 2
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
        y_diff_reward = 0
        #if step_time > delay:
        error_band = 10
        coeff = 1e9
        scale = 0.2

        # once we get to this point this goes into affect
        if (self.min_episode_errors < np.array([20]*3)).all():
            if not self.message_once:
                print("===========================")
                print("Average below threshold!!! Ep=", self.episode_counter, " MAE=", self.min_episode_errors)
                print("===========================")
                self.message_once = True


            if self.stage == 2:
                if not self.show_stage2_message:
                    print("===========================")
                    print("STAGE 2!!! Ep=", self.episode_counter)
                    print("===========================")
                    self.show_stage2_message = True
                max_allowed_diff = 0.05
                y_diff = np.abs(self.y - self.last_y)
                max_diff = np.max(y_diff)
                if max_diff <= max_allowed_diff:
                    #Weight more at the beginning
                    #TODO change to step waves
                    if (self.true_error <= error_band).all():
                        w = self.pulse_width - step_time
                        e_scale = (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))
                        y_diff_reward = 1e4 * (1 - max_diff**scale) * e_scale


            # Next get this down
            if (self.true_error <= error_band).all():
                if (self.omega_target == np.zeros(3)).all():
                    self.y_at_zero.append(self.y)
                    if np.max(self.y) < 0.2:
                        # scale this by the error so you get more points closer to the target
                        #min_y_reward = coeff * (1 - np.average(self.y)**scale) * (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))
                        min_y_reward = coeff * (1 - np.max(self.y)**scale) * (np.linalg.norm([error_band]*3) - np.linalg.norm(self.true_error))


        
        #d_y = -1e3 * np.max(np.abs(self.y - self.last_y)) * (step_time > delay)
        rewards = [
            y_diff_reward,
            min_y_reward,
            #min_y,
            #d_y,
            # reduce error
            # TODO does delaying this matter or help?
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
    def doing_nothing_penalty(self, penalty=1e9):
        total_penalty = 0 
        # No control signal being used

    
        #step_time =  (self.sim_time-self.command_start_time) 
    
        # If new command and the output has not changed penalize
        """
        if not (self.last_omega_target == self.omega_target).all():
            # if there is a new command and the agent
            # never changes the output then penalize
            if self.command_counter > 1:#*2: 
                if (self.last_command_y == self.y).all() and not self.command_did_change: 
                    penalty -= 1e9 
                else:
                    self.command_did_change = True
        """


        # These always apply
        if np.sum(self.y == 0) > 2 and not (self.omega_target == np.zeros(3)).all():
            total_penalty -= penalty 
        # All high, should only happen on a punch out, not for attitude control
        if (self.y == 1).all():
            total_penalty -= penalty
        return total_penalty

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
        self.episode_counter += 1
        self.command_start_time = 0
        self.target_reached = np.array([False, False, False])
        self.episode_errors = []
        self.ep_rewards = []
        self.stage = 0
        self.ys = []
        self.es = []
        self.step_rise_reached = False
        self.ep_inband_counter = 0
        self.prev_shaping = None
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


