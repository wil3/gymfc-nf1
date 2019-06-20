""" 
Implementation of DDPG - Deep Deterministic Policy Gradient

Algorithm and hyperparameter details can be found here: 
    http://arxiv.org/pdf/1509.02971v2.pdf

Author: Sid Mysore
* Modified from code posted by Patrick Emami
"""

import os
import tensorflow as tf
import tensorflow.contrib as tc
import numpy as np
import pickle
import gym
from gym import wrappers

import argparse
import pprint as pp

from neuroflight_trainer.trainers.fc_learning_utils import FlightLog
from neuroflight_trainer.gyms.step import StepErrDeltaErrEnv
from neuroflight_trainer.gyms.step import StepErrDeltaErMotorEnv
from neuroflight_trainer.gyms.ramp import RampErrDeltaErrEnv

from DDPG_utils.openai_replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from DDPG_utils.DDPG_nets import ActorNetwork, CriticNetwork
from DDPG_utils.noise import OrnsteinUhlenbeckActionNoise

from baselines.common.schedules import LinearSchedule

# ===========================
#   Tensorflow Summary Ops
# ===========================

def build_summaries():
    episode_reward = tf.Variable(0.)
    tf.summary.scalar("Reward", episode_reward)
    episode_ave_max_q = tf.Variable(0.)
    tf.summary.scalar("Qmax Value", episode_ave_max_q)

    summary_vars = [episode_reward, episode_ave_max_q]
    summary_ops = tf.summary.merge_all()

    return summary_ops, summary_vars

def train(sess, env, args, actor, critic, actor_noise, saver):

    # Set up summary Ops
    summary_ops, summary_vars = build_summaries()

    sess.run(tf.global_variables_initializer())
    writer = tf.summary.FileWriter(args['summary_dir'], sess.graph)

    # Initialize target network weights
    actor.update_target_network()
    critic.update_target_network()

    # Initialize replay memory
    if args['prioritized_replay']:
        replay_buffer = PrioritizedReplayBuffer(int(args['buffer_size']), alpha=args['prioritized_replay_alpha'])
        beta_schedule = LinearSchedule(args['prioritized_replay_beta_iters'], initial_p=args['prioritized_replay_beta'], final_p=1.0)
    else:
        replay_buffer = ReplayBuffer(size=int(args['buffer_size']))
        beta_schedule = None

    # Needed to enable BatchNorm. 
    # This hurts the performance on Pendulum but could be useful
    # in other environments.
    # tflearn.is_training(True)

    training_states_log = []
    training_rewards = []
    training_actions = []

    t_steps = 0

    for i in range(int(args['max_episodes'])):
        s = env.reset()

        ep_reward = 0
        ep_ave_max_q = 0

        episode_state_log = []
        episode_state_log.append(s)
        
        net_episode_rewards = []
        net_episode_rewards.append(ep_reward)

        episode_action_log = []
        episode_action_log.append(0)

        terminal = False
        j = 0

        while not terminal:

            # Added exploration noise
            a = actor.predict(np.reshape(s, (1, actor.s_dim))) + actor_noise()

            s2, r, terminal, info = env.step(a[0])
            t_steps += 1
            j += 1

            # print('Step '+str(j)+'; Reward: '+str(r))
            
            replay_buffer.add(obs_t=np.reshape(s, (actor.s_dim,)), action=np.reshape(a, (actor.a_dim,)), reward=r,obs_tp1=np.reshape(s2, (actor.s_dim,)), done=terminal)

            # Keep adding experience to the memory until
            # there are at least minibatch size samples
            if replay_buffer.__len__() > int(args['minibatch_size']):
                if args['prioritized_replay']:
                    exp = replay_buffer.sample(int(args['minibatch_size']), beta=beta_schedule.value(t_steps))
                    (s_batch, a_batch, r_batch, s2_batch, t_batch, batch_weights, batch_idx) = exp
                else:
                    s_batch, a_batch, r_batch, s2_batch, t_batch = replay_buffer.sample(int(args['minibatch_size']))
                    batch_weights, batch_idx = np.ones_like(r_batch), None

                # Calculate targets
                target_q = critic.predict_target(
                    s2_batch, actor.predict_target(s2_batch))

                y_i = []
                for k in range(int(args['minibatch_size'])):
                    if t_batch[k]:
                        y_i.append(r_batch[k])
                    else:
                        y_i.append(r_batch[k] + critic.gamma * target_q[k])

                # Update the critic given the targets
                y_target = np.reshape(y_i, (int(args['minibatch_size']), 1))
                batch_weights = np.reshape(batch_weights, (int(args['minibatch_size']),1))
                predicted_q_value, _ = critic.train(
                    s_batch, a_batch, y_target , batch_weights)

                # y_target = Target; predicted_q_value = Q(s,a)
                # TD_error := y_target - predicted_q_value
                td_error = y_target - predicted_q_value
                if args['prioritized_replay']:
                    new_priorities = np.abs(td_error) + args['prioritized_replay_eps']
                    replay_buffer.update_priorities(batch_idx, new_priorities)

                ep_ave_max_q += np.amax(predicted_q_value)

                # Update the actor policy using the sampled gradient
                a_outs = actor.predict(s_batch)
                grads = critic.action_gradients(s_batch, a_outs)
                actor.train(s_batch, grads[0])

                # Update target networks
                actor.update_target_network()
                critic.update_target_network()

            s = s2
            ep_reward += r

            episode_state_log.append(s)
            net_episode_rewards.append(ep_reward)
            episode_action_log.append(a[0])

            if terminal:

                summary_str = sess.run(summary_ops, feed_dict={
                    summary_vars[0]: ep_reward,
                    summary_vars[1]: ep_ave_max_q / float(j)
                })

                writer.add_summary(summary_str, i)
                writer.flush()

                print('| Reward: {:d} | Episode: {:d} | Steps elapsed: {:d} | Qmax: {:.4f}'.format(int(ep_reward), \
                                i, t_steps, (ep_ave_max_q / float(j))))

                j = 0

                if i%10 == 0 and i > 0:
                    model_save_path = args['logdir'] + 'CKPT_ep' + str(i) + '_Train_' + args['train_spec'] + '.ckpt'
                    save_path = saver.save(sess, model_save_path)
                    print("Model saved in path: %s" % save_path)

        training_states_log.append(episode_state_log)
        training_rewards.append(net_episode_rewards)
        training_actions.append(episode_action_log)

    train_fname = args['logdir'] + 'Train_' + args['train_spec'] + '.pickle'
    pickle_out = open(train_fname,'wb')
    pickle.dump({'states':training_states_log, 'rewards':training_rewards, 'actions':training_actions}, pickle_out)
    pickle_out.close()

def main(args):
    if (args['logdir'][-1] is not '/') or (args['logdir'][-1] is not '\\'):
        args['logdir'] = args['logdir'] + '/'
    if not os.path.isdir(args['logdir']):
        os.makedirs(args['logdir'])
    
    if args['mode'] == 'GPU':
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
    elif args['mode'] == 'CPU':
        config = tf.ConfigProto(device_count = {'GPU': 0})
    else:
        raise RuntimeError('Unhandled run mode')

    with tf.Session(config=config) as sess:
        env = gym.make(args['env'])

        env.seed(int(args['random_seed']))

        np.random.seed(int(args['random_seed']))
        tf.set_random_seed(int(args['random_seed']))

        net_config = [400,300]
        layer_norm_flag = True 

        # Determine if the action space is continuous or discrete:
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        action_bound = env.action_space.high

        # print('Action bound: '+str(action_bound))
        
        # Ensure action bound is symmetric
        assert (np.abs(env.action_space.low) == env.action_space.high).all()

        actor = ActorNetwork(sess, state_dim, action_dim, action_bound,
                             float(args['actor_lr']), float(args['tau']),
                             int(args['minibatch_size']), layer_norm=layer_norm_flag, hidden_config=net_config)

        critic = CriticNetwork(sess, state_dim, action_dim,
                               float(args['critic_lr']), float(args['tau']),
                               float(args['gamma']),
                               actor.get_num_trainable_vars(),layer_norm=layer_norm_flag, hidden_config=net_config)
        
        actor_noise = OrnsteinUhlenbeckActionNoise(mu=np.zeros(action_dim))

        saver = tf.train.Saver()

        train(sess, env, args, actor, critic, actor_noise, saver)

        model_save_path = args['logdir'] + 'MODEL_Train_' + args['train_spec'] + '.ckpt'
        save_path = saver.save(sess, model_save_path)
        print("Model saved in path: %s" % save_path)

        env.close()

        #saver.restore(sess, model_save_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='provide arguments for DDPG agent')

    # agent parameters
    parser.add_argument('--actor-lr', help='actor network learning rate', default=0.0001)
    parser.add_argument('--critic-lr', help='critic network learning rate', default=0.001)
    parser.add_argument('--gamma', help='discount factor for critic updates', default=0.99)
    parser.add_argument('--tau', help='soft target update parameter', default=0.001)
    parser.add_argument('--buffer-size', help='max size of the replay buffer', default=2000000)
    parser.add_argument('--minibatch-size', help='size of minibatch for minibatch-SGD', default=256) #64

    # run parameters
    parser.add_argument('--random-seed', help='random seed for repeatability', type=int, default=1234)
    parser.add_argument('--max-episodes', help='max num of episodes to do while training', type=int, default=1000) #500
    parser.add_argument('--mode', help='CPU or GPU?', default='GPU')
    parser.add_argument('--prioritized_replay', help='Use PER', action='store_true')
    parser.add_argument('--prioritized_replay_alpha', help='PER Alpha', type=float, default=0.5)
    parser.add_argument('--prioritized_replay_beta', help='PER Beta', type=float, default=0.5)
    parser.add_argument('--prioritized_replay_beta_iters', help='Iterations over which to increase prioritized replay beta', type=int, default=75000)
    parser.add_argument('--prioritized_replay_eps', help='PER eps', type=float, default=1e-6)

    # Logging
    parser.add_argument('--train_spec', help='Train spec to include in log file', default='default_spec')
    parser.add_argument('--summary-dir', help='directory for storing tensorboard info', default='./Logs/results/default_summary')
    parser.add_argument('--logdir', help='Directory to store logs', default='Logs/default_logs')

    # Gym stuff
    """ Currently don't support monitor """
    parser.add_argument('--env', help='env_id to launch', default='gymfc_step_e-de-v1')
    # parser.add_argument('--render-env', help='render the gym env', action='store_true')

    parser.set_defaults(prioritized_replay=False)
    # parser.set_defaults(use_gym_monitor=False)

    args = vars(parser.parse_args())
    
    pp.pprint(args)

    main(args)