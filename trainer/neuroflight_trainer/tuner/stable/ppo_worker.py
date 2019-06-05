import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH

from hpbandster.core.worker import Worker

import logging
logging.basicConfig(level=logging.DEBUG)
from neuroflight_trainer.trainers.checkpoint_validator import evaluate
import gym
from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
import os
import os.path
import time
import datetime
import subprocess
import numpy as np

from stable_baselines.common.policies import MlpPolicy
from stable_baselines.common.vec_env import SubprocVecEnv
from stable_baselines import PPO1
#from stable_baselines import PPO2
#from neuroflight_trainer.task_plotter import TaskPlotter
#from baselines.ppo1.run_flightcontrol import train

class PPOWorker(Worker):

    def __init__(self, ckpt_freq = 100000, **kwargs):
        super().__init__(**kwargs)
        self.TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
        self.aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
        self.env_id = "gymfc_step-v1"
        self.ckpt_freq = ckpt_freq

    def get_commit_hash(self):
        out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
        commit = out.stdout.strip()
        return commit

    def get_training_name(self):
        now = datetime.datetime.now()
        timestamp = now.strftime('%y%m%d-%H%M%S')
        nounce = np.random.randint(0, 10000)
        return "stable_baselines_" + self.get_commit_hash() + "_" + timestamp + "_" + str(nounce)

    def compute(self, config, budget, working_directory, *args, **kwargs):
        """
        The budge is defined by how long to run training, for us it is the number
        of time steps of the simulation
        """
        env = gym.make(self.env_id)
        #n_cpu = 1
        #env = SubprocVecEnv([lambda: gym.make(self.env_id) for i in range(n_cpu)])

        training_dir = os.path.join(self.TRAINING_HOME, self.get_training_name())
        ckpt_dir = os.path.join(training_dir, "checkpoints")
        if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)

        eval_results_dir = os.path.join(training_dir, "validation")
        seed = np.random.randint(0, 1e6)#int(time.time()* 1e6) 

        """
        model = PPO2(MlpPolicy, env, 
                     n_steps = config["batchsize"],
                    gamma= config["gamma"],
                     learning_rate=config["lr"],
                     lam=config["lam"],
                     nminibatches = config["batchsize"],
                     noptepochs = config["epochs"]
                     )
        """
        model = PPO1(MlpPolicy, env,
                    optim_stepsize=config["lr"],
                    optim_batchsize = config["batchsize"],
                    gamma= config["gamma"],
                    lam=config["lam"],
                    optim_epochs = config["epochs"],
                    timesteps_per_actorbatch = config["horizon"],
                    schedule = config["schedule"]
                     )
        model.learn(total_timesteps=budget)
        name = os.path.join(ckpt_dir, "ppo2")
        model.save(name)
        """
        train(
            env, 
            budget, 
            seed, 
            None,
            ckpt_dir,
            False,
            None,
            self.ckpt_freq, 
            schedule = config["schedule"], 
            optim_stepsize = config["lr"], 
            horizon = config["horizon"], 
            optim_batchsize = config["batchsize"],
            optim_epochs = config["epochs"],
            gamma = config["gamma"],
            lambda_ = config["lam"]
            )
        """

        #val_score = self.evaluate_accuracy(chpt_dir, eval_results_dir)
        val_score = self.evaluate_accuracy(env, model, num_trials=10)
        env.close()
        return  ({
            "loss" : val_score, # This is what is trying to be minimized
            "info" : {}
        
        })

    def evaluate_accuracy(self, env, model, num_trials=1):

        all_errors = []
        for i in range(num_trials):
            obs = env.reset()
            while True:
                action, _states = model.predict(obs, deterministic=True)
                obs, rewards, done, info = env.step(action)
                err = np.abs(env.omega_target - env.imu_angular_velocity_rpy)
                all_errors.append(err)
                if done:
                    break
        return np.average(all_errors)

    def evaluate_accuracy2(self, checkpoint_dir, eval_results_dir):

        seed = 1
        num_trials = 10
        trainer = "baseline"



        # Run the actual model
        evaluate(self.env_id, 
                 num_trials,
                 seed,
                 eval_results_dir, 
                 checkpoint_dir, 
                 False, 
                 None, 
                 trainer=trainer)

        # Compute accuracy (should be essentially the reward function)
        p = TaskPlotter(eval_results_dir)
        metrics = p.average_performance()
        return metrics["errors"]

    @staticmethod
    def get_configspace():
        cs = CS.ConfigurationSpace()
        lr = CSH.UniformFloatHyperparameter('lr', lower=1e-6, upper=1e-2, default_value=1e-4, log=True)
        batchsize = CSH.UniformIntegerHyperparameter('batchsize', lower=16, upper=256, default_value=32)
        horizon = CSH.UniformIntegerHyperparameter('horizon', lower=256, upper=2000, default_value=500)
        epochs = CSH.UniformIntegerHyperparameter('epochs', lower=1, upper=50, default_value=10)

        schedule = CSH.CategoricalHyperparameter('schedule',["linear", "constant"], default_value="linear")

        lam = CSH.UniformFloatHyperparameter('lam', lower=0, upper=1, default_value=0.95)
        gamma = CSH.UniformFloatHyperparameter('gamma', lower=0, upper=1, default_value=0.99)

        cs.add_hyperparameters([lr, batchsize,  epochs, schedule, horizon, lam, gamma])

        return cs

if __name__ == "__main__":
	worker = PPOWorker(ckpt_freq=100, run_id='0')
	cs = worker.get_configspace()
	config = cs.sample_configuration().get_dictionary()
	print(config)
	res = worker.compute(config=config, budget=400, working_directory='.')
	print(res)
