import numpy as np
import math

def state_error_deltaerror(ac):
    err_rad = np.array(list(map(math.radians, ac.measured_error)))# / math.radians(self.max_rate)
    last_err_rad = np.array(list(map(math.radians, ac.last_measured_error)))
    error_delta = (err_rad - last_err_rad)
    return np.concatenate([err_rad, error_delta]) 

def state_error_deltaerror_y(ac):
    err_rad = np.array(list(map(math.radians, ac.measured_error)))# / math.radians(self.max_rate)
    last_err_rad = np.array(list(map(math.radians, ac.last_measured_error)))
    error_delta = (err_rad - last_err_rad)
    return np.concatenate([err_rad, error_delta, ac.y]) 

def state_error_quat(ac):
    err_rad = np.array(list(map(math.radians, ac.measured_error))) / math.radians(1000)
    q = ac.imu_orientation_quat
    return np.concatenate([err_rad, q]) 

def state_error_motor(ac):
    max_rpm = 21e3
    err_rad = np.array(list(map(math.radians, ac.measured_error)))
    rpm_norm = ac.esc_motor_angular_velocity/max_rpm 
    return np.concatenate([err_rad, rpm_norm]) 

def state_error_quat_motor(ac):
    max_rpm = 21e3
    err_rad = np.array(list(map(math.radians, ac.measured_error))) / math.radians(1000)
    q = ac.imu_orientation_quat
    rpm_norm = self.esc_motor_angular_velocity/max_rpm 
    return np.concatenate([err_rad, q, rpm_norm]) 
