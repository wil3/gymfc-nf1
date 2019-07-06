import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH

from hpbandster.core.worker import Worker

import logging
logging.basicConfig(level=logging.DEBUG)
from neuroflight_trainer.trainers.checkpoint_validator import evaluate, BaselinesPolicy
import gym
import os
import os.path
import time
import datetime
import subprocess
import numpy as np


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.logging.set_verbosity(tf.logging.ERROR)

from mpi4py import MPI
from baselines.ppo1.mlp_policy import MlpPolicy
from baselines.common import set_global_seeds
from baselines.ppo1 import pposgd_simple
import baselines.common.tf_util as U
from baselines import logger

class PPOWorker(Worker):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
        self.aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"


        self.env_id = "gymfc_continuous-v1"

    def get_commit_hash(self):
        out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
        commit = out.stdout.strip()
        return commit

    def get_training_name(self):
        now = datetime.datetime.now()
        timestamp = now.strftime('%y%m%d-%H%M%S')
        nounce = np.random.randint(0, 10000)
        return "baselines_" + self.get_commit_hash() + "_" + timestamp + "_" + str(nounce)

    def compute(self, config, budget, working_directory, *args, **kwargs):
        """
        The budge is defined by how long to run training, for us it is the number
        of time steps of the simulation
        """
        print ("Testing config ", config)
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
        train(
            env, 
            num_timesteps = budget, 
            seed = seed, 
            flight_log_dir = None,
            ckpt_dir = ckpt_dir,
            render = False,
            restore_dir = None,
            ckpt_freq = budget, # This means it will only save the last one
            schedule = config["schedule"], 
            optim_stepsize = config["lr"], 
            horizon = config["horizon"], 
            optim_batchsize = config["batchsize"],
            optim_epochs = config["epochs"],
            gamma = config["gamma"],
            lambda_ = config["lam"]
            )
        """
        #sess = U.single_threaded_session()
        with U.single_threaded_session() as sess:

            #sess.__enter__()

            logger.set_level(logger.DISABLED)
            workerseed = seed
            def policy_fn(name, ob_space, ac_space):
                return MlpPolicy(name=name, ob_space=ob_space, ac_space=ac_space,
                    hid_size=config["num_nodes"], num_hid_layers=2)
            flight_log = None
            env.seed(workerseed)
            set_global_seeds(workerseed)
            pposgd_simple.learn(
                    env, 
                    policy_fn,
                    max_timesteps=budget,
                    timesteps_per_actorbatch=config["horizon"],
                    entcoeff=config["entropy_regularization"],
                    clip_param=config["clip"],
                    optim_epochs=config["epochs"], 
                    optim_stepsize=config["lr"], 
                    optim_batchsize=config["batchsize"],
                    gamma=config["gamma"], 
                    lam=config["lam"], 
                    schedule="linear",
                    flight_log = None,
                    ckpt_dir = ckpt_dir,
                    restore_dir = None,
                    save_timestep_period= budget 
                    )

        #sess.__exit__()

        #val_score = self.evaluate_accuracy(chpt_dir, eval_results_dir)
        val_score = self.evaluate_accuracy(env, ckpt_dir, num_trials=1)
        print ("Score=", val_score)
        env.close()
        return  ({
            "loss" : val_score, # This is what is trying to be minimized
            "info" : {}
        
        })

    def run_validation_trials(self, env, pi, num_trials):
        all_rewards = []
        for i in range(num_trials):
            obs = env.reset()
            while True:
                ac = pi.action(obs, None, None, None)
                obs, rewards, done, info = env.step(ac)
                all_rewards.append(rewards)
                if done:
                    break
        # Rewards are negative so make this positive because the tuner
        # will minimize
        return np.abs(np.average(all_rewards))

    def evaluate_accuracy(self, env, checkpoint_dir, num_trials = 1):

        checkpoint = tf.train.get_checkpoint_state(checkpoint_dir) 
        # Path to the most-recent model checkpoint.
        input_checkpoint = checkpoint.model_checkpoint_path
        print ("Using checkpoint=", input_checkpoint)
        score = 0
        with tf.Session() as sess:
            saver = tf.train.import_meta_graph(input_checkpoint + '.meta', clear_devices=True)
            saver.restore(sess, input_checkpoint)
            pi = BaselinesPolicy(sess)
            score = self.run_validation_trials(env, pi, num_trials)
        return score 

    @staticmethod
    def get_configspace():
        cs = CS.ConfigurationSpace()
        lr = CSH.UniformFloatHyperparameter('lr', lower=1e-5, upper=3e-4, default_value=1e-4, log=True)
        batchsize = CSH.UniformIntegerHyperparameter('batchsize', lower=32, upper=2048, default_value=64, log=True)

        horizon = CSH.UniformIntegerHyperparameter('horizon', lower=32,
                                                   upper=2048, default_value=2048, log=True)

        epochs = CSH.UniformIntegerHyperparameter('epochs', lower=3, upper=10, default_value=10)

        schedule = CSH.CategoricalHyperparameter('schedule',["linear", "constant"], default_value="linear")
        
        lam = CSH.UniformFloatHyperparameter('lam', lower=0.9, upper=0.95, default_value=0.95)
        gamma = CSH.UniformFloatHyperparameter('gamma', lower=0.8, upper=0.99, default_value=0.99)

        entropy = CSH.UniformFloatHyperparameter("entropy_regularization",
                                                 lower=0, upper=1,
                                                 default_value=0)

        clip = CSH.UniformFloatHyperparameter("clip",
                                                 lower=0, upper=1,
                                                 default_value=0.2)

        num_nodes = CSH.UniformIntegerHyperparameter('num_nodes', lower=32, upper=256, default_value=64, log=True)
        cs.add_hyperparameters([lr, batchsize,  epochs, horizon, lam, gamma,
                                entropy, clip, num_nodes])


        return cs

if __name__ == "__main__":
	worker = PPOWorker(run_id='0')
	cs = worker.get_configspace()
	config = cs.sample_configuration().get_dictionary()
	print(config)
	res = worker.compute(config=config, budget=1, working_directory='.')
	print(res)
