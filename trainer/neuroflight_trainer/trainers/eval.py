import argparse
import gym
try:
    import gymfc
except:
    import gym_flightcontrol

#from mpi4py import MPI

import tensorflow as tf
import os.path
import sys
import numpy as np
import math

from gym import error, spaces, utils
import traceback
import time
import queue
from multiprocessing import Process,Queue
from baselines.common.fc_learning_utils import FlightLog


class Policy(object):
    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        pass
    def reset(self):
        pass


class ActorPolicy(Policy):

    def __init__(self, actor):
        self.actor = actor

    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        ac, _ = self.actor.pi(state,apply_noise=False, compute_Q=False)
        return  ac

    def reset(self):
        pass

class PbPolicy(Policy):
    def __init__(self, sess, input_tensor, output_tensor):
        self.sess = sess
        self.input_tensor = input_tensor
        self.output_tensor = output_tensor


    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        y_out = self.sess.run(self.output_tensor, feed_dict={self.input_tensor:[state] })
        return y_out[0]

    def reset(self):
        pass

class TensorforcePolicy(Policy):
    def __init__(self, sess, x1, x2, x3, y):
        self.sess = sess
        self.x1 = x1
        self.x2 = x2
        self.x3 = x3
        self.y = y


    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        y_out = self.sess.run(self.y, feed_dict={self.x1:[state], self.x2:True, self.x3:True })
        return y_out[0]

    def reset(self):
        pass

class MLPPolicy(Policy):
    def __init__(self, pi):
        self.pi = pi

    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        #as per humanoid example
        ac,_ = self.pi.act(False, state)
        return ac

    def reset(self):
        pass

class PIDPolicy(Policy):
    def __init__(self):
        self.r = [2, 10, 0.005]# 16
        self.p = [10, 10, 0.005]# 55
        self.y = [4, 50, 0.0]
        self.controller = PIDController(pid_roll = self.r, pid_pitch = self.p, pid_yaw =self.y )

    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        desired = list(map(math.degrees, desired))
        actual = list(map(math.degrees, actual))
        motor_values = np.array(self.controller.calculate_motor_values(sim_time, desired, actual))
        # Need to scale from 1000-2000 to -1:1
        return np.array( [ (m - 1000)/500  - 1 for m in motor_values])

    def reset(self):
        self.controller = PIDController(pid_roll = self.r, pid_pitch = self.p, pid_yaw = self.y )

def build_setpoints(bounds, step=10):
    setpoints = []
    rate = np.linspace(bounds[0], bounds[1], step, endpoint=True)
    for r in rate:
        for p in rate:
            for y in rate:
                sp = np.array([r,p,y])
                setpoints.append(sp)
    return setpoints

def eval(env, pi, num_trials, flight_log, discover_envelope=False, envelope_sample=0, sp=None, include_input=False, percent_done=-1, fixed=False):
    setpoints=[]
    ep_number = 0
    #print_progress(0, num_trials, prefix = 'Progress:', suffix = 'Complete', bar_length = 50)
    if discover_envelope:
        setpoints = build_setpoints(env.omega_bounds, envelope_sample)
        num_trials = len(setpoints)
        print (setpoints)
    elif fixed:
        #num of each
        setpoints.append(np.zeros(3))
        rate_pos = np.linspace(0, env.omega_bounds[1], num_trials)[1:]
        for i in range(num_trials-1):
            setpoints.append(np.array([rate_pos[i], 0, 0]))
            setpoints.append(np.array([-rate_pos[i], 0, 0]))
        for i in range(num_trials-1):
            setpoints.append(np.array([0, rate_pos[i], 0]))
            setpoints.append(np.array([0, -rate_pos[i], 0]))
        for i in range(num_trials-1):
            setpoints.append(np.array([0,0, rate_pos[i]]))
            setpoints.append(np.array([0,0,-rate_pos[i]]))
        num_trials = len(setpoints)
    if sp:
        setpoints.append(sp)

    for i in range(num_trials):
        pi.reset()
        ob = env.reset(percent_done=percent_done)
        if len(setpoints) > 0:
            env.omega_target = np.array(setpoints.pop(0))
            print ("Setpoint set at command line, setting to ", env.omega_target)
        sim_time = 0
        actual = np.zeros(3)
        while True:
            #ac,_ = pi.act(False, ob)
            try: #gym_flightcontrol
                desired = env.sp_rates
                actual = env.current_rate_rpy
            except:
                try: #gymfc
                    actual=env.obs.angular_velocity_rpy
                except: #gymfc-dev 
                    try:
                        actual = env.true_angular_velocity_rpy
                    except:
                        print ("IMU values not set!")
                desired = env.omega_target


            ac = pi.action(ob, env.sim_time, desired, actual)

            ob, reward, done, info = env.step(ac)
            if include_input:
                if "debug" in info:
                    info["debug"].update({"obs": np.array_str(ob)})
                else:
                    info["debug"] = {"obs": np.array_str(ob)}

            flight_log.add(ep_number, ob, reward, ac, info)

            if done:
                flight_log.save(ep_number)
                flight_log.clear()
                ep_number += 1
                #ob = env.reset()
                #print_progress(ep_number + 1, num_trials, prefix = 'Progress:', suffix = 'Complete', bar_length = 50)
                break
    env.close()

def realtime_env(rate, world, assets_dir):
    """ Use the simulator that is continuously executing"""
    env = gymfc.envs.gazebo_env.GazeboEnv(motor_count=4, world=world, gz_assets=assets_dir)
    env.render()

def load_graph(frozen_graph_filename):
# We load the protobuf file from the disk and parse it to retrieve the 
# unserialized graph_def
    with tf.gfile.GFile(frozen_graph_filename, "rb") as f:
        graph_def = tf.GraphDef()
        graph_def.ParseFromString(f.read())

# Then, we import the graph_def into a new Graph and returns it 
    with tf.Graph().as_default() as graph:
# The name var will prefix every op/nodes in your graph
# Since we load everything in a new graph, this is not needed
        tf.import_graph_def(graph_def, name="prefix")
    return graph

def evaluate(alg, env_id, num_trials, seed, flight_log_dir, model_dir, render,  checkpoint_path=None, q=None, fixed=False, percent_done=-1, discover_envelope=False, envelope_sample=0, input=[], num_input_nodes=None, num_output_nodes=None, sp=None, include_input=False):
    env = None
    try:
        
        checkpoint = tf.train.get_checkpoint_state(model_dir) 
        input_checkpoint = checkpoint.model_checkpoint_path
        #rank = MPI.COMM_WORLD.Get_rank()
        workerseed = 0# seed + 1000000 * rank
        flight_log = FlightLog(flight_log_dir)

        env = gym.make(env_id)
        env.seed(workerseed)

        with tf.Session(graph=tf.Graph()) as sess:
            saver = tf.train.import_meta_graph(input_checkpoint + '.meta', clear_devices=True)
            saver.restore(sess, input_checkpoint)
            graph = tf.get_default_graph()
            x1 = graph.get_tensor_by_name('ppo/state-state:0') 
            x2 = graph.get_tensor_by_name('ppo/deterministic:0')
            x3 = graph.get_tensor_by_name('ppo/independent:0')
            y = graph.get_tensor_by_name('ppo/actions-and-internals/action/sample/add_1:0')

            pi = TensorforcePolicy(sess, x1, x2, x3, y)
            eval(env, 
                 pi, 
                 num_trials, 
                 flight_log, 
                 discover_envelope, 
                 envelope_sample,
                 sp=sp, 
                 include_input=include_input, 
                 fixed=fixed)
            #y_out = sess.run(y, feed_dict={x1:[ob], x2:True, x3:True })
            #print ("Out=", y_out)

    except Exception as e:
        print("exception=", e)
        traceback.print_tb(sys.exc_info()[2])
        if env:
            env.close()
        if q:
            q.put(e)
        else:
            raise e




class OndemandEvals:
    def __init__(self):
        """ List of done names without extension (which equal there destination directory)"""
        self.done_queue = []
        """ List of checkpoint file names for processing relative to the checkpoint directory"""
        self.processing_queue = []

    def _update_eval_queue(self, checkpoint_dir):

        ckpt = tf.train.get_checkpoint_state(checkpoint_dir)
        # Ordered newest to oldest
        #print ("Done queue=", self.done_queue)
        # This call is returning  absolute paths
        for path in ckpt.all_model_checkpoint_paths:
            checkpoint_filename = os.path.split(path)[-1]
            #print ("Checkpoint exists?", path)
            if tf.train.checkpoint_exists(path):
                meta_file = path + ".meta"
                if os.path.isfile(meta_file):
                    
                    #name = os.path.splitext(checkpoint_filename)[0]
                    checkpoint_timestep = checkpoint_filename.split("-")[-1]
                    #print ("Checkpoint timestemp parsed=", checkpoint_timestep)
                    if (checkpoint_timestep not in self.done_queue and
                    checkpoint_filename not in self.processing_queue):
                        print ("Adding to queue ", checkpoint_filename)
                        self.processing_queue.append(checkpoint_filename)
                else:
                    print ("Meta file doesnt exist", meta_file)


    def get_immediate_subdirectories(self, a_dir):
        return [name for name in os.listdir(a_dir)
            if os.path.isdir(os.path.join(a_dir, name))]

    def monitor(self, alg, env_id, num_trials, seed, flight_log_dir, graph, render, max_timesteps, incbounds=False, fixed=False):
        checkpoint_dir = graph

        c=0
        while not os.path.isdir(graph):
            #raise SystemExit("If in monitoring mode graph parameter must be directory of the checkpoints")
            print("[WARN {}] Directory {} doesn't exist yet, waiting until created...".format(c, graph))
            time.sleep(30)
            c+=1

        max_timestep = 0
        current_timestep = 0
        # If restarting see which ones have already been completed and add to the done queue
        self.done_queue = self.get_immediate_subdirectories(flight_log_dir)
        while True:
            self._update_eval_queue(checkpoint_dir)
            if len(self.processing_queue) > 0:
                print ("Process queue=", self.processing_queue)
                relpath = self.processing_queue.pop(0)
                print ("Popping from queue to process ", relpath)
                checkpoint_path = os.path.join(checkpoint_dir, relpath)
                # Use the flight log path as the parent directory and separate each by its own checkpoint
                #dir_name = os.path.splitext(relpath)[0]
                checkpoint_timestep = int(relpath.split("-")[-1])

                log_dir = os.path.join(flight_log_dir, str(checkpoint_timestep) + "/")
                q = Queue()
                if incbounds:
                    percent_done = checkpoint_timestep/max_timesteps
                    p = Process(target=evaluate, args=(alg, env_id, num_trials, seed, log_dir, graph, render, checkpoint_path, q,fixed, percent_done))
                else: 
                    p = Process(target=evaluate, args=(alg, env_id, num_trials, seed, log_dir, graph, render, checkpoint_path,q,fixed))
                p.start()
                p.join()
                self.done_queue.append(str(checkpoint_timestep))
                if checkpoint_timestep >= max_timesteps:
                    break

                try:
                    error = q.get(block=False)
                    raise error
                except  queue.Empty as e:
                    pass
                print ("Evaluation process complete, going to sleep")
                #evaluate(alg, env_id, num_trials, seed, log_dir, graph, render, discover_envelope, checkpoint_path=checkpoint_path)

            # If there is nothing to process then wait before checking 
            if len(self.processing_queue) == 0:
                time.sleep(5)



if __name__ == "__main__":

    parser = argparse.ArgumentParser("Evaluate each algorithm")
    parser.add_argument('--env-id', type=str, default='')
    parser.add_argument('--num-trials', type=int, default=1)
    parser.add_argument('--seed', help='RNG seed', type=int, default=17)
    parser.add_argument('--log-dir', type=str, default='./')
    parser.add_argument('--graph', type=str, help="Requireed if using a neural controller, if directory is given looks for checkpoint otherwise specify PB file", default='./')
    parser.add_argument('--alg', help="NN type is required if using a checkpoint rather than PB. Options are: pid, trpo, ppo, ddpg", type=str, default="pid")
    parser.add_argument('--render', help="Display GUI", action="store_true" )

    parser.add_argument('--envelope', help="Test multiple fixed rates to discover the envelope, use the environments bounds for min and max rates", action="store_true" )
    parser.add_argument('--envelope-samples', help="Using the environment bounds, how many samples do we want to take?", type=int )

    parser.add_argument('--mode', help="step, continuous")
    parser.add_argument('--assets', help="Gazebo assets directory")
    parser.add_argument('--world', help="World file")

    parser.add_argument('--monitor', action="store_true")
    parser.add_argument('--max-timesteps', type=int, help="Required with monitor so we know when done")

    parser.add_argument('--sp', nargs='+', type=float, help="Setpoint in radians. Specify roll pitch and yaw. ")
    parser.add_argument('--input', nargs='+', type=float, help="If not using the environment but testing specific input use this", default=[])
    parser.add_argument('--include-input', help="include the input in the log", default=False, action='store_true')
    parser.add_argument('--num-input-nodes', type=int, default=None)
    parser.add_argument('--num-output-nodes', type=int, default=None)
    parser.add_argument('--incbounds', action="store_true")
    parser.add_argument('--no-scale', help="Dont use scaling by openai",  action="store_true")
    parser.add_argument('--fixed', help="Set fixed setpoints to use, only use with environments that have a fixed setpoint", action="store_true")
    args = parser.parse_args()


    if args.monitor:
        e = OndemandEvals()
        e.monitor(args.alg, args.env_id, args.num_trials, args.seed, args.log_dir, args.graph, args.render, args.max_timesteps, args.incbounds, args.fixed)

    elif args.input:
        evaluate(args.alg, args.env_id, args.num_trials, args.seed, args.log_dir, args.graph, args.render, discover_envelope=args.envelope, envelope_sample=args.envelope_samples, input=args.input, num_input_nodes=args.num_input_nodes, num_output_nodes=args.num_output_nodes)
    elif args.sp:
        evaluate(args.alg, args.env_id, args.num_trials, args.seed, args.log_dir, args.graph, args.render, discover_envelope=args.envelope, envelope_sample=args.envelope_samples, sp=args.sp, include_input=args.include_input)
    else:
        evaluate(args.alg, args.env_id, args.num_trials, args.seed, args.log_dir, args.graph, args.render, discover_envelope=args.envelope, envelope_sample=args.envelope_samples)
    #realtime_env(args.assets, args.world)


