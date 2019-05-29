import gym
from neuroflight_trainer.trainers.fc_learning_utils import FlightLog
from neuroflight_trainer.gyms.step import StepEnv
from neuroflight_trainer.gyms.step import StepMotorEnv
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


def get_commit_hash():
    out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
    commit = out.stdout.strip()
    return commit

def get_training_name():
    now = datetime.datetime.now()
    timestamp = now.strftime('%y%m%d-%H%M%S')
    nounce = np.random.randint(0, 10000)
    return "stable_baselines_" + get_commit_hash() + "_" + timestamp + "_" + str(nounce)

def validate(env, model, logger=None):
    obs = env.reset()
    ep_number = 0
    while True:
        action, _states = model.predict(obs, deterministic=True)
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

def callback(_locals, _globals):
    """
    Callback called at each step (for DQN an others) or after n steps (see ACER or PPO2)
    :param _locals: (dict)
    :param _globals: (dict)
    """
    global n_steps, best_mean_reward
    #print ("Step=",_locals["timesteps_so_far"] )
    # Print stats every 10000 calls

    if (n_steps + 1) % 100 == 0:
        log_filepath = os.path.join(eval_results_dir, str(n_steps))
        os.makedirs(log_filepath, exist_ok=True)
        print ("Validating model at timestep =", n_steps)
        logger = FlightLog(log_filepath)
        validate(env, model, logger) 
    n_steps += 1
    return True


#if __name__ == "__main__":
TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"


#env_id = "gymfc_step-v1"
#env_id = "gymfc_step_motor-v1"
env_id = "gymfc_step_motor_clipped-v1"
env = gym.make(env_id)
#n_cpu = 1
#env = SubprocVecEnv([lambda: gym.make(self.env_id) for i in range(n_cpu)])

training_dir = os.path.join(TRAINING_HOME, get_training_name())
ckpt_dir = os.path.join(training_dir, "checkpoints")
if not os.path.exists(ckpt_dir):
	os.makedirs(ckpt_dir)

eval_results_dir = os.path.join(training_dir, "validation")
seed = np.random.randint(0, 1e6)#int(time.time()* 1e6) 

#Best found configuration: {'batchsize': 65, 'epochs': 49, 'gamma': 0.26101471531401765, 'horizon': 990, 'lam': 0.9346194873354369, 'lr': 0.00015098919827810487, 'schedule': 'linear'}

total_timesteps = 5e6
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
    "batchsize":64,
    "gamma": 0.99,
    "lam": 0.95,
    "epochs": 10,
    "horizon": 1000,
    "schedule":"linear"
}


policy_kwargs = dict(act_fun=tf.nn.tanh, net_arch=[32, 32])
model = PPO1(MlpPolicy, env,
             policy_kwargs=policy_kwargs,
	    optim_stepsize=config["lr"],
	    optim_batchsize = config["batchsize"],
	    gamma= config["gamma"],
	    lam=config["lam"],
	    optim_epochs = config["epochs"],
	    timesteps_per_actorbatch = config["horizon"],
	    schedule = config["schedule"]
	     )
model.learn(total_timesteps=total_timesteps, callback=callback)
name = os.path.join(ckpt_dir, "ppo1")
model.save(name)

#validate(env, model, logger)
