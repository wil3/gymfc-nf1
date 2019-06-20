import numpy as np
import tensorflow as tf
import csv
import os

class FlightLog:
    #BAND_TOL_PERCENT = 0.05     
    BAND_TOL_PERCENT = 0.1     
    # FIXME
    #MIN_BAND = 0.00872 * 2 #1 deg        
    MIN_BAND = 2 #1 deg        
    def __init__(self, save_dir=None):
        self.log = []
        self.save_dir = save_dir
        if self.save_dir and not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # Build dynamically
        self.log_fieldnames = [] 

        self.reward_sum = 0

        self.precision = 6

        self.sp = np.zeros(3)
        self.last_sp = []
        self.error_sum_rpy = np.zeros(3)
        self.error_sum = 0
        self.steps = np.ones(3)

        self.velocity_reached=np.array([False, False, False])

        self.omega_jerk_sum = 0
        self.pwm_jerk_sum = 0
        self.effort_sum = 0

        self.summary_fieldnames = [] 
        self.ep_summary = {}

        self.max_sim_time = 0
        self.step_count = 0

        self.debug_labels = []

    def is_target_reached(self, desired, actual):
        band = np.maximum(self.MIN_BAND, desired * self.BAND_TOL_PERCENT)
        return ((np.abs(actual) >= (np.abs(desired) - band)) & (np.sign(actual) == np.sign(desired)))

    def add_list(self, step, state, r, action, info):
        for i in info:
            self.add(step, state, r, action, i)

    def add(self, state, reward, action, actual, target, motor_velocity,
            dbg=None):
        record = state.tolist() + [reward] + action.tolist() + actual.tolist() + target.tolist() + motor_velocity.tolist()
        if dbg:
            for key, val in dbg.items():
                if type(val) == np.ndarray:
                    record += val.tolist()
                    if not ("dbg-{}-0".format(key) in self.debug_labels):
                        for i in range(len(val)):
                            self.debug_labels.append("dbg-{}-{}".format(key, i))
                else:
                    record += [val]
                    if not "dbg-" + key in self.debug_labels:
                        self.debug_labels.append("dbg-" + key)

        #record = np.concatenate([[state], [reward], [action], [target]])

        self.log.append(record)

    def save(self, index, input_size):
        input_header = ""
        for i in range(input_size):
            input_header += "x{},".format(i)
        header = input_header + "r, y0, y1, y2, y3, actual_r, actual_p, actual_y, desired_r, desired_p, desired_y, rpm0, rpm1, rpm2, rpm3" 
        if len(self.debug_labels) > 0:
            header +=","
            header += ",".join(self.debug_labels)

        index = len([name for name in os.listdir(self.save_dir) if os.path.isfile(os.path.join(self.save_dir, name))])
        data = np.array(self.log)
        filename =  "trial-{}.csv".format(index)
        filepath = os.path.join(self.save_dir, filename)
        print ("Saving flight log to ", filepath)
        np.savetxt(filepath, data, delimiter=",", header=header)

        
    def add2(self, step, state, r, action, info, iteration):

        if isinstance(info, list):
            self.add_list(step, state, r, action, info)


        # Add order to appear when saved to file
        record = {}


        # Remove step and sim time to save space logging
        # since these are sequential
        
        #record = {'step': step}
        #if "step" not in self.log_fieldnames:
        #    self.log_fieldnames.append("step")

        # Get out of info if exists
        if "sim_time" in info:
            if not info["sim_time"]:
                return 
            record["sim_time"] = info["sim_time"]
            self.max_sim_time = info["sim_time"]
            if "sim_time" not in self.log_fieldnames:
                self.log_fieldnames.append("sim_time")

        record["reward"] = self._format(r)
        if "reward" not in self.log_fieldnames:
            self.log_fieldnames.append("reward")

        self.reward_sum += r

        sp=None
        sp_prefix=None
        if "desired_rate" in info: #gymfc-dev
            sp = info["desired_rate"]
            sp_prefix = "desired_rate_"
        elif "sp" in info: #gymfc
            sp = info["sp"]
            sp_prefix = "sp_"

        # We are now tracking the setpoin so it can be added to the summary
        # file
        self.sp = sp

        if sp_prefix:
            # Only write when the sp changes to save logging space
            # for episodic this will only occur the first time, continuous
            # will change
            if len(self.last_sp) == 0 or (self.last_sp != sp).any():
                record.update({"{}r".format(sp_prefix): self._format(sp[0]), "{}p".format(sp_prefix): self._format(sp[1]), "{}y".format(sp_prefix): self._format(sp[2])})
            else:
                record.update({"{}r".format(sp_prefix): "", "{}p".format(sp_prefix): "", "{}y".format(sp_prefix): ""})
            self.last_sp = sp

            if "{}r".format(sp_prefix) not in self.log_fieldnames:
                self.log_fieldnames += ['{}r'.format(sp_prefix), '{}p'.format(sp_prefix), '{}y'.format(sp_prefix)]

        if "measured_rate" in info:
            rpy = info["measured_rate"]
            record.update({"measured_rate_r": self._format(rpy[0]), "measured_rate_p": self._format(rpy[1]), "measured_rate_y": self._format(rpy[2])})
            if "measured_rate_r" not in self.log_fieldnames:
                self.log_fieldnames += ["measured_rate_r", "measured_rate_p", "measured_rate_y"]
        
        rpy = []
        rpy_prefix = None
        rpy_keys = []
        if "true_rate" in info:
            rpy = info["true_rate"]
            rpy_keys = ["true_rate_r","true_rate_p","true_rate_y"]
        elif "current_rpy" in info:
            rpy = info["current_rpy"]
            rpy_keys = ["r", "p", "y"]


        if len(rpy) > 0:

            record.update({rpy_keys[0]: self._format(rpy[0]),
                           rpy_keys[1]: self._format(rpy[1]), 
                           rpy_keys[2]: self._format(rpy[2])})
            if rpy_keys[0] not in self.log_fieldnames:
                self.log_fieldnames += rpy_keys 
        
            self.error_sum += np.sum(np.abs(sp - rpy))
            self.error_sum_rpy += np.abs(sp - rpy)


	
        if "measured_motor" in info:
            measured_rpm_motor = info["measured_motor"]
            record.update({"measured_rpm_m0": self._format(measured_rpm_motor[0]), "measured_rpm_m1": self._format(measured_rpm_motor[1]), "measured_rpm_m2": self._format(measured_rpm_motor[2]), "measured_rpm_m3":
                           self._format(measured_rpm_motor[3])}) 
            if "measured_rpm_m0" not in self.log_fieldnames:
                self.log_fieldnames += ["measured_rpm_m0", "measured_rpm_m1", "measured_rpm_m2", "measured_rpm_m3"]

        if "true_rpm" in info:
            true_rpm_motor = info["true_rpm"]
            record.update({"true_rpm_m0": self._format(true_rpm_motor[0]), "true_rpm_m1": self._format(true_rpm_motor[1]), "true_rpm_m2": self._format(true_rpm_motor[2]), "true_rpm_m3":
                           self._format(true_rpm_motor[3])}) 
            if "true_rpm_m0" not in self.log_fieldnames:
                self.log_fieldnames += ["true_rpm_m0", "true_rpm_m1", "true_rpm_m2", "true_rpm_m3"]


        y_fields = []
        for i in range(len(action)):
            key = "y{}".format(i)
            y_fields.append(key)
            record.update({key : self._format(action[i])})
        if "y0" not in self.log_fieldnames:
            self.log_fieldnames += y_fields

        if "pwm0" in info:
            pwm_fields = []
            for i in range(4):
                key = "pwm{}".format(i)
                pwm_fields.append(key)
                record.update({key : self._format(info[key])})
            if "pwm0" not in self.log_fieldnames:
                self.log_fieldnames += pwm_fields



        """
        for i in range(len(state)): 
            state_name = "s{}".format(i)
            record[state_name] = self._format(state[i])
            if state_name not in self.log_fieldnames:
                self.log_fieldnames.append(state_name)
        """

        """
        if "health" in info:
            record["health"] = info["health"]
            if "health" not in self.log_fieldnames:
                self.log_fieldnames.append("health")
        if "axis" in info:
            record["axis"] = info["axis"]
            if "axis" not in self.log_fieldnames:
                self.log_fieldnames.append("axis")
        """
        add = False 
        if "debug" in info:
            debug = info["debug"]
            #add = debug["log"]
            for key, val in debug.items():
                log_key = "dbg-{}".format(key)
                record[log_key] = val
                if log_key not in self.log_fieldnames:
                    self.log_fieldnames.append(log_key)

        if "summary" in info:
            summary = info["summary"]
            self.ep_summary = summary
            for key, val in summary.items():
                if key not in self.summary_fieldnames:
                    self.summary_fieldnames.append(key)


        # Now update all of the summary variables that will be added to the 
        # progress.csv file

        if "omega_jerk" in info:
            self.omega_jerk_sum += np.sum(np.abs(info["omega_jerk"]))
        if "pwm_jerk" in info:
            self.pwm_jerk_sum += np.sum(np.abs(info["pwm_jerk"]))

        action_scale = (np.clip(action, -1, 1) + 1)/2.
        self.effort_sum = self.effort_sum + action_scale 
        # Only will count if all are reached though
        self.velocity_reached |= self.is_target_reached(sp, rpy)

        #if add: 
        self.step_count += 1
        self.log.append(record)

    def _format(self, value):
        return "{:.6f}".format(value)

    def is_wave(self):
        if len(self.observation_history) > 2:
# We are rounding these because very small chnages (ie -8) are triggering this
            current = np.round(self.observation_history[-1].true_angular_velocity_rpy)
            previous_1 = np.round(self.observation_history[-2].true_angular_velocity_rpy)
            delta_current = current - previous_1
            slope_dir_rpy = np.sign(delta_current)
            slope_direction_changed = (slope_dir_rpy != self.last_slope_dir_rpy) & np.logical_not(np.isnan(self.last_slope_dir_rpy))
            self.last_slope_dir_rpy = slope_dir_rpy

            slopes_not_zero = np.abs(slope_dir_rpy)
            
            should_apply_penalty = self.axis_enabled * slopes_not_zero * np.nan_to_num(slope_direction_changed)

    def clear(self):
        self.effort_sum = 0
        self.sp = np.zeros(3)
        self.velocity_reached=np.array([False, False, False])
        self.log = []
        self.error_sum = 0
        self.reward_sum = 0
        self.step_count = 0
        self.error_sum_rpy = np.zeros(3)
        self.omega_jerk_sum = 0
        self.pwm_jerk_sum = 0
        self.last_sp = []
        self.debug_labels = []

    def save2(self, episode):
        """ If a filename isn't provided then just use the episode number """ 

        self.save_progress(episode)

        # Now dump the data collected for the task
        filename =  "ep-{}.csv".format(episode)
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'w', newline='') as csvfile:
            log_writer = csv.DictWriter(csvfile,
                                         fieldnames=self.log_fieldnames)
            log_writer.writeheader()
            for record in self.log:
                log_writer.writerow(record)
        return filepath

    def save_progress(self, ep):
        fieldnames = ["ep","sp_r","sp_p","sp_y","total_reward", "error_sum", "total_time", "e_r", "e_p", "e_y","steps_taken", "omega_jerk", "pwm_jerk","velocity_reached", "effort"]
        filename = "progress.csv"
        filepath = os.path.join(self.save_dir,filename)
        file_exists = os.path.isfile(filepath)
        # TODO add ci
        with open(filepath, 'a', newline='') as csvfile:
            log_writer = csv.DictWriter(csvfile,
                                         fieldnames=fieldnames)
            if not file_exists:
                log_writer.writeheader()

            ep_summary = {"ep": ep, 
                          "sp_r": self.sp[0],
                          "sp_p": self.sp[1],
                          "sp_y": self.sp[2],
                          "total_reward": self.reward_sum, 
                          "total_time": self.max_sim_time, 
                          "error_sum": self.error_sum, 
                          "e_r": self.error_sum_rpy[0], 
                          "e_p":self.error_sum_rpy[1], 
                          "e_y":self.error_sum_rpy[2], 
                          "steps_taken":self.step_count, 
                          "omega_jerk": self.omega_jerk_sum, 
                          "pwm_jerk": self.pwm_jerk_sum,
                          "velocity_reached": self.velocity_reached.all()*1,
                          "effort": np.sum(self.effort_sum)}
            log_writer.writerow(ep_summary)




