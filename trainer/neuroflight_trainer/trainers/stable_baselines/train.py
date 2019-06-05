import gym
from neuroflight_trainer.trainers.fc_learning_utils import FlightLog
from neuroflight_trainer.gyms.step import StepErrDeltaErrEnv
from neuroflight_trainer.gyms.step import StepErrDeltaErMotorEnv
from neuroflight_trainer.gyms.ramp import RampErrDeltaErrEnv
import os
import os.path
import time
import datetime
import subprocess
import numpy as np

from stable_baselines.common.policies import MlpPolicy
from stable_baselines.common.vec_env import SubprocVecEnv
from stable_baselines import PPO1
import tensorflow as tf

total_timesteps = 10e6
"""
config = {
    "lr": 0.000150989,
    "batchsize":65,
    "gamma": 0.26101471531401765,
    "lam": 0.9346194873354369,
    "epochs": 49,
    "horizon": 990,
    "schedule":"linear"
}
"""
config = {
    "lr": 1e-4,
    "batchsize":32,
    "gamma": 0.99,
    "lam": 0.95,
    "epochs": 10,
    "horizon": 500,
    "schedule":"linear"
}

TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
#env_id = "gymfc_step_e-de-v1"
#env_id = "gymfc_step_e-de-rpm-v1"
env_id = "gymfc_ramp_e-de-v1"
##########################################################################
# Dont edit below this line
#########################################################################

def get_commit_hash():
    out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
    commit = out.stdout.strip()
    return commit

def get_training_name():
    now = datetime.datetime.now()
    timestamp = now.strftime('%y%m%d-%H%M%S')
    nounce = np.random.randint(0, 10000)
    return "stable_baselines_" + get_commit_hash() + "_" + timestamp + "_" + str(nounce)

def validate(env, logger=None):
    global model
    obs = env.reset()
    ep_number = 0
    while True:
        action, _states = model.predict(obs)
        obs, rewards, done, info = env.step(action)
        if logger:
            logger.add(obs, 
                           rewards, 
                           action, 
                           env.imu_angular_velocity_rpy, 
                           env.omega_target,
                           env.esc_motor_angular_velocity)
        if done:
            logger.save(ep_number, obs.shape[0])
            logger.clear()
            ep_number += 1
            break

t_mean_reward, n_steps = -np.inf, 0
next_timestep = 1e5

def callback(_locals, _globals):
    """
    Callback called at each step (for DQN an others) or after n steps (see ACER or PPO2)
    :param _locals: (dict)
    :param _globals: (dict)
    """
    global n_steps, best_mean_reward,next_timestep
    
    #print ("Step=",_locals["timesteps_so_far"] )
    # Print stats every 10000 calls
    total_steps =_locals["timesteps_so_far"]
    if total_steps >=  next_timestep:
        log_filepath = os.path.join(eval_results_dir, str(total_steps))
        os.makedirs(log_filepath, exist_ok=True)
        print ("Validating model at timestep =", total_steps)
        logger = FlightLog(log_filepath)
        validate(env, logger) 
        next_timestep += 1e5
    n_steps += 1
    return True

#n_cpu = 1
#env = SubprocVecEnv([lambda: gym.make(self.env_id) for i in range(n_cpu)])

env = gym.make(env_id)

training_dir = os.path.join(TRAINING_HOME, get_training_name())
ckpt_dir = os.path.join(training_dir, "checkpoints")
if not os.path.exists(ckpt_dir):
	os.makedirs(ckpt_dir)

eval_results_dir = os.path.join(training_dir, "validation")
seed = np.random.randint(0, 1e6)#int(time.time()* 1e6) 

#Best found configuration: {'batchsize': 65, 'epochs': 49, 'gamma': 0.26101471531401765, 'horizon': 990, 'lam': 0.9346194873354369, 'lr': 0.00015098919827810487, 'schedule': 'linear'}



policy_kwargs = dict(act_fun=tf.nn.tanh, net_arch=[32, 32])
model = PPO1(MlpPolicy, env,
             policy_kwargs=policy_kwargs,
	    optim_stepsize=config["lr"],
	    optim_batchsize = config["batchsize"],
	    gamma= config["gamma"],
	    lam=config["lam"],
	    optim_epochs = config["epochs"],
	    timesteps_per_actorbatch = config["horizon"],
	    schedule = config["schedule"],
            entcoeff=0.0
	     )
model.learn(total_timesteps=total_timesteps, callback=callback)
name = os.path.join(ckpt_dir, "ppo1")
model.save(name)

#validate(env, model, logger)
