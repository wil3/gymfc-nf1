from baselines.ppo1.run_flightcontrol import train
from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
import os.path
import time
import datetime
import subprocess
import numpy as np
import gym

def get_commit_hash():
    out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
    commit = out.stdout.strip()
    return commit

def get_training_name():
    now = datetime.datetime.now()
    timestamp = now.strftime('%y%m%d-%H%M%S')
    return "baselines_" + get_commit_hash() + "_" + timestamp

if __name__ == '__main__':

    TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
    aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"

    training_dir = os.path.join(TRAINING_HOME, get_training_name())
    print ("Storing results to ", training_dir)

    # Algorithm parameters
    timesteps = 10e6
    # Uses time to init RNG
    seed = np.random.randint(0, 1e6)#int(time.time()* 1e6) 
    #flight_log_dir =  os.path.join(training_dir, "logs")
    ckpt_dir = os.path.join(training_dir, "checkpoints")
    render = False
    ckpt_freq = 100000
    schedule = "linear"
    #schedule = "constant"
    step_size = 1e-4
    #step_size = 5.8e-5
    #horizon = 1000 
    horizon = 1000
    #horizon = 256 
    batchsize = 128
    #batchsize = 2028 
    #horizon = 512 
    #batchsize = 2048 
    epochs = 10
    gamma = 0.99

    #env_id = "gymfc_ramp_e-de-v1"
    #env_id = "gymfc_step_e-de-v1"
    #env_id = "gymfc_continuous_e-de-v1"
    #env_id = "gymfc_iter_e-de-v1"
    #env_id = "gymfc_iter_e-q-v1"
    env_id = "gymfc_continuous-v1"
    env = gym.make(env_id)
    #env = gym.make("gymfc_ref2-v2")
   # env = gym.make("gymfc-v1")

    #env.noise_sigma = 5
    #env.noise_sigma = 1

    train(
        env, 
        timesteps, 
        seed, 
        None,
        ckpt_dir,
        render,
        None,
        ckpt_freq, 
        schedule = schedule, 
        optim_stepsize = step_size, 
        horizon = horizon, 
        optim_batchsize = batchsize,
        optim_epochs = epochs,
        gamma = gamma
        )

