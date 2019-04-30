import argparse
import os
#from gymfc.envs.fc_env import FlightControlEnv 
import numpy as np
import time
#from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv

from tensorforce import TensorForceError
from neuroflight_trainer.trainers.tensorforce_trainer.openai_gym import GymFCEnv

def step_sim(env, ac, delay=0):
    """ Evaluate an environment with the given policy """
    time.sleep(5)
    ob = env.reset()
    while True:
        #print ("T=", env.sim_time)
        ob,  done, reward = env.execute(ac)

        if delay > 0:
            time.sleep(delay)
        if done:
            print ("Done!")
            break
    env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser("Step the simulator with the given motor values.")
    parser.add_argument('aircraftconfig', help="File path of the aircraft SDF.")
    parser.add_argument('value', nargs='+', type=float, help="List of control signals, one for each motor.")
    parser.add_argument('--gymfc-config', default=None, help="Option to override default GymFC configuration location.")
    parser.add_argument('--delay', default=0, type=float, help="Second delay betwee steps for debugging purposes.")
    parser.add_argument('--max-sim-time', default=1, type=float, help="Time in seconds the sim should run for.")


    args = parser.parse_args()

    # Environment parameters
    max_sim_time = 30 # seconds
    max_command_change = 800 # max deg/s change between commands
    omega_bounds = [-1200, 1200]

    """
    env =GyroErrorGyroDeltaErrorNoReturnToZeroEnv(
        omega_bounds,
        max_command_change,
        max_sim_time = max_sim_time, 
        aircraft_config = args.aircraftconfig)
    """
    env =GymFCEnv(
        omega_bounds,
        max_command_change,
        max_sim_time = max_sim_time, 
        aircraft_config = args.aircraftconfig)

    step_sim(env, np.array(args.value), delay=args.delay)


