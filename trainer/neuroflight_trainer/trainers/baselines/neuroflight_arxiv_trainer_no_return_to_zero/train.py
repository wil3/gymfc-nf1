from baselines.ppo1.run_flightcontrol import train
from neuroflight_trainer.neuroflight_arxiv_trainer_no_return_to_zero import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
import os.path
import time
import datetime
import subprocess

def get_commit_hash():
    out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
    commit = out.stdout.strip()
    return commit

def get_training_name():
    t=datetime.date.fromtimestamp(time.time())
    timestamp = t.strftime('%y%m%d-%H%M%S')
    return get_commit_hash() + "_" + timestamp

if __name__ == '__main__':

    TRAINING_HOME = "/home/wil/workspace/buflightdev/training_results"

    training_dir = os.path.join(TRAINING_HOME, get_training_name())
    print ("Storing results to ", training_dir)

    # Algorithm parameters
    timesteps = 10e6
    seed = 0 
    #flight_log_dir =  os.path.join(training_dir, "logs")
    ckpt_dir = os.path.join(training_dir, "checkpoints")
    render = True
    ckpt_freq = 100000
    schedule = "linear"
    step_size = 1e-4
    horizon = 500
    batchsize = 32
    epochs = 10

    # Environment parameters
    aircraft_config="/home/wil/workspace/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
    max_sim_time = 30 # seconds
    max_command_change = 800 # max deg/s change between commands
    omega_bounds = [-1200, 1200]

    env = GyroErrorGyroDeltaErrorNoReturnToZeroEnv( 
        omega_bounds,
        max_command_change,
        max_sim_time = max_sim_time, 
        aircraft_config = aircraft_config)

    train(
        env, 
        timesteps, 
        seed, 
        #flight_log_dir, # Only log during evaluation
        ckpt_dir = ckpt_dir,
        render = render,
        ckpt_freq = ckpt_freq, 
        schedule = schedule, 
        optim_stepsize = step_size, 
        horizon = horizon, 
        optim_batchsize = batchsize,
        optim_epochs = epochs
        )

