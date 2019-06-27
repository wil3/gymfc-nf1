import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH

from hpbandster.core.worker import Worker

import logging
logging.basicConfig(level=logging.INFO)
from neuroflight_trainer.trainers.checkpoint_validator import evaluate, TensorforcePolicy
import gym
from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
import os
import os.path
import time
import datetime
import subprocess
import numpy as np

import json

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.logging.set_verbosity(tf.logging.ERROR)

from tensorforce.agents import Agent
from tensorforce.execution import Runner
from tensorforce.contrib.openai_gym import OpenAIGym
from neuroflight_trainer.trainers.fc_learning_utils import FlightLog

class TFWorker(Worker):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.TRAINING_HOME = "/data/wil/projects/gymfc/training/results"
        self.aircraft_config="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"

        config_home="/data/wil/projects/gymfc/training/software/gymfc-nf1/trainer/neuroflight_trainer/trainers/tensorforce_trainer/configs"
        self.network = os.path.join(config_home, "network.json")
        self.agent = os.path.join(config_home, "agent.json")

        self.env_id = "gymfc_step_e-de-v1"

    def get_commit_hash(self):
        out = subprocess.run(["git", "describe", "--always"], stdout=subprocess.PIPE, encoding="utf-8")
        commit = out.stdout.strip()
        return commit

    def get_training_name(self):
        now = datetime.datetime.now()
        timestamp = now.strftime('%y%m%d-%H%M%S')
        nounce = np.random.randint(0, 10000)
        return "tensorforce_" + self.get_commit_hash() + "_" + timestamp + "_" + str(nounce)

    def compute(self, config, budget, working_directory, *args, **kwargs):
        """
        The budge is defined by how long to run training, for us it is the number
        of time steps of the simulation
        """
        print ("Testing config ", config)

        #n_cpu = 1
        #env = SubprocVecEnv([lambda: gym.make(self.env_id) for i in range(n_cpu)])

        training_dir = os.path.join(self.TRAINING_HOME, self.get_training_name())
        ckpt_dir = os.path.join(training_dir, "checkpoints")
        if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)

        ckpt_file = os.path.join(ckpt_dir, "tensorforce")
        print ("Checkpoint directory=", ckpt_file)
        

        validation_dir = os.path.join(training_dir, "validation")
        if not os.path.exists(validation_dir):
                os.makedirs(validation_dir)
        flight_log = FlightLog(validation_dir)

        environment = OpenAIGym(gym_id=self.env_id)
        with open(self.agent, 'r') as fp:
            agent = json.load(fp=fp)

        agent["saver"]["directory"] = None
        agent["saver"]["steps"] = 0

        agent["update_mode"]["batch_size"] = config["batchsize"]
        agent["update_mode"]["frequency"] = config["horizon"]
        agent["memory"]["capacity"] = config["horizon"] * config["batchsize"]
        agent["step_optimizer"]["learning_rate"] = config["lr"]
        agent["optimization_steps"] = config["epochs"]
        agent["discount"] = config["gamma"]
        agent["gae_lambda"] = config["lam"]
        agent["entropy_regularization"] = config["entropy_regularization"]

        with open(self.network, 'r') as fp:
            network = json.load(fp=fp)

        preprocessing_config = [
            {
                "type": "standardize"
            }
        ]

        # Force guassian distribution rather than beta
        ac = environment.actions
        #ac.pop('min_value')
        #ac.pop('max_value')

        agent = Agent.from_spec(
            spec=agent,
            kwargs=dict(
                states=environment.states,
                actions=ac,
                network=network,
                states_preprocessing=preprocessing_config,
            )
        )

        runner = Runner(
            agent=agent,
            environment=environment,
            repeat_actions=1
        )

        def episode_finished(r, id_):
            #print ("Ep=", r.global_episode, " Budget=", budget)
            if r.global_episode >= budget:
                print ("Saving model.")
                r.agent.save_model(ckpt_file)
            return True 

        runner.run(
            num_episodes = budget,
            deterministic=False,
            episode_finished=episode_finished
        )

        print ("Finished, evaluating...")
        val_score = self.evaluate_accuracy(environment, ckpt_dir, flight_log, num_trials=3)
        runner.close()
        print ("Score=", val_score)
        return  ({
            "loss" : val_score, # This is what is trying to be minimized
            "info" : {}
        
        })

    def run_validation_trials(self, env, pi, num_trials, flight_log):
        all_rewards = []
        env.gym.seed(0)
        for i in range(num_trials):
            obs = env.reset()
            while True:
                ac = pi.action(obs, None, None, None)
                obs, done, rewards = env.execute(ac)
                flight_log.add(obs, 
                               rewards, 
                               ac, 
                               env.gym.imu_angular_velocity_rpy, 
                               env.gym.omega_target,
                               env.gym.esc_motor_angular_velocity,
                               dbg=env.gym.dbg)
                all_rewards.append(rewards)
                if done:
                    flight_log.save(i, obs.shape[0])
                    flight_log.clear()
                    break
        # Rewards are negative so make this positive because the tuner
        # will minimize
        return np.abs(np.average(all_rewards))

    def evaluate_accuracy(self, env, checkpoint_dir, flight_log, num_trials = 1):

        checkpoint = tf.train.get_checkpoint_state(checkpoint_dir) 
        # Path to the most-recent model checkpoint.
        input_checkpoint = checkpoint.model_checkpoint_path
        print ("Using checkpoint=", input_checkpoint)
        score = 0
        with tf.Session() as sess:
            saver = tf.train.import_meta_graph(input_checkpoint + '.meta', clear_devices=True)
            saver.restore(sess, input_checkpoint)
            pi = TensorforcePolicy(sess)
            score = self.run_validation_trials(env, pi, num_trials, flight_log)
        return score 

    @staticmethod
    def get_configspace():
        cs = CS.ConfigurationSpace()
        lr = CSH.UniformFloatHyperparameter('lr', lower=1e-4, upper=1e-2, default_value=1e-3, log=True)
        batchsize = CSH.UniformIntegerHyperparameter('batchsize', lower=32, upper=5120, default_value=32)
        horizon = CSH.UniformIntegerHyperparameter('horizon', lower=32,
                                                   upper=2048, default_value=500)
        epochs = CSH.UniformIntegerHyperparameter('epochs', lower=3, upper=10, default_value=10)

        lam = CSH.UniformFloatHyperparameter('lam', lower=0.9, upper=0.95, default_value=0.95)
        gamma = CSH.UniformFloatHyperparameter('gamma', lower=0.8, upper=0.99, default_value=0.99)
        entropy = CSH.UniformFloatHyperparameter("entropy_regularization",
                                                 lower=1e-4, upper=1e-2,
                                                 default_value=0.01)
        cs.add_hyperparameters([lr, batchsize,  epochs, horizon, lam, gamma,
                                entropy])

        return cs

if __name__ == "__main__":
	worker = TFWorker(run_id='0')
	cs = worker.get_configspace()
	config = cs.sample_configuration().get_dictionary()
	print(config)
	res = worker.compute(config=config, budget=2, working_directory='.')
	print(res)
