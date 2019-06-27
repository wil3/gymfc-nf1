import argparse

#from mpi4py import MPI

import tensorflow as tf
import os.path
import sys
import numpy as np
import math

import traceback
import time
import queue
from multiprocessing import Process,Queue
from neuroflight_trainer.trainers.fc_learning_utils import FlightLog
#from neuroflight_trainer.trainers.tensorforce_trainer.openai_gym import GymFCEnv
from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
from tensorforce.contrib.openai_gym import OpenAIGym
from neuroflight_trainer.trainers.pid import  PIDController



def action_to_control_signal(action, action_low, action_high):
    """ Action output is going to be the NN output which if 
    from tanh will be [-1:1] and will need to be converted to [0:1]"""

    y_low = 0
    y_high = 1

    ac = np.clip(action, action_low, action_high)
    return ((y_high - y_low) * (ac - action_low) / (action_high - action_low)) + y_low

class Policy(object):
    def __init__(self, action_low=None, action_high=None):
        self.action_low = action_low
        self.action_high = action_high
    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        pass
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
    def __init__(self, sess, action_low=None, action_high=None):
        self.action_low = action_low
        self.action_high = action_high
        self.internals = np.zeros((1, 2, 32))



        super().__init__(action_low=action_low, action_high=action_high)
        graph = tf.get_default_graph()
        self.x1 = graph.get_tensor_by_name('ppo/state-state:0') 
        self.x2 = graph.get_tensor_by_name('ppo/deterministic:0')
        self.x3 = graph.get_tensor_by_name('ppo/independent:0')

        # For Beta
        #self.y = graph.get_tensor_by_name('ppo/actions-and-internals/action/sample/add_1:0')
        self.y = graph.get_tensor_by_name('ppo/actions-and-internals/action/sample/motor_output:0')

        # For Gaussian
        #self.y = graph.get_tensor_by_name('ppo/actions-and-internals/action/parameterize/Reshape:0')

        # XXX From testing found out this should be initialized to all zeros,
        # np.zeros((2, 32))
        #self.input_internals = graph.get_tensor_by_name('ppo/internal-internal_lstm0_state:0')
        #self.output_internals = graph.get_tensor_by_name('ppo/actions-and-internals/layered-network/apply/internal_lstm0/apply/stack:0')
        self.sess = sess


    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
        #fetches = [self.y, self.output_internals]
        y_out = self.sess.run(self.y, feed_dict={self.x1:[state], 
                                                  self.x2:True,
                                                 self.x3:True 
                                                 })
                                                 #self.input_internals:self.internals})

        #print ("\tNN Output=", y_out)
        # XXX What is the output activation
        #output = y_out[0][0] #self._action_to_control_signal(y_out[0])
        output = y_out[0] #self._action_to_control_signal(y_out[0])
        #self.internals = y_out[1][:]
        return output

class BaselinesPolicy(Policy):
    def __init__(self, sess):
        graph = tf.get_default_graph()
        self.x = graph.get_tensor_by_name('pi/ob:0') 
        self.y = graph.get_tensor_by_name('pi/pol/final/BiasAdd:0')
        self.sess = sess

    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):

        y_out = self.sess.run(self.y, feed_dict={self.x:[state] })
        return y_out[0]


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
        self.r = [1.8, 28, 0.05]# 16
        #self.p = [4, 0, 0]# [5, 0, 0]
        self.p = [2.4, 40.67, 0.0354]# [5, 0, 0]
        self.y = [2, 5, 0.0]
        #self.r = [1.5, 0, 0]# 16
        #self.p = [1, 0, 0]# 55
        #self.y = [1, 0, 0.0]
        #self.r = [0.5, 5, 0.005]# 16
        #self.p = [10, 10, 0.005]# 55
        #self.y = [4, 50, 0.0]
        self.controller = PIDController(pid_roll = self.r, pid_pitch = self.p, pid_yaw =self.y )

    def action(self, state, sim_time=0, desired=np.zeros(3), actual=np.zeros(3) ):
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

def execute_flight(env, pi, num_trials, flight_log, discover_envelope=False, envelope_sample=0, sp=None, fixed=False, max_sim_time=None):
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
        # Force the command not to change
        if hasattr(env.gym, "command_step_range"):
            env.gym.command_step_range = [1e6, 1e7] 
        else:
            env.gym.command_time_range = [1e6, 1e7] 

    for i in range(num_trials):
        pi.reset()
        ob = env.reset()
        if len(setpoints) > 0:
            env.gym.omega_target = np.array(setpoints.pop(0))
            print ("Setpoint set at command line, setting to ", env.gym.omega_target)
        sim_time = 0
        actual = np.zeros(3)
        while True:

            ac = pi.action(ob, env.gym.sim_time,env.gym.omega_target, env.gym.imu_angular_velocity_rpy)
            #print ("Input ", ob, " Output=", ac)

            ob, done, reward = env.execute(ac)
            #print ("OB=", ob, " RPY=", env.gym.imu_angular_velocity_rpy, " Target=", env.gym.omega_target)
            #for key,value in env.gym.dbg.items():
            #    print ("\t{}={:.4f}".format(key, value))

            flight_log.add(ob, 
                           reward, 
                           #ac, 
                           env.gym.y,
                           env.gym.imu_angular_velocity_rpy, 
                           env.gym.omega_target,
                           env.gym.esc_motor_angular_velocity,
                           dbg=env.gym.dbg)

            if done:
                flight_log.save(ep_number, ob.shape[0])
                flight_log.clear()
                ep_number += 1
                break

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

def evaluate(gym_id,
             num_trials, 
             seed, 
             evaluation_results_dir, 
             model_dir = None, 
             render = False,  
             checkpoint_path=None, 
             exception_q=None, 
             fixed=False, 
             trainer=None,
             sp=[]):
    env = OpenAIGym(gym_id=gym_id)
    

    try:
        
        #rank = MPI.COMM_WORLD.Get_rank()
        workerseed = 0# seed + 1000000 * rank
        flight_log = FlightLog(evaluation_results_dir)

        env.gym.seed(workerseed)

        pi = None
        if trainer == "pid":
            pi = PIDPolicy()
            execute_flight(env, 
                 pi, 
                 num_trials, 
                 flight_log, 
                sp=sp)
        else:
            checkpoint = tf.train.get_checkpoint_state(model_dir) 
            input_checkpoint = checkpoint.model_checkpoint_path
            print ("Using checkpoint=", input_checkpoint)
            with tf.Session() as sess:
                saver = tf.train.import_meta_graph(input_checkpoint + '.meta', clear_devices=True)
                saver.restore(sess, input_checkpoint)
                if trainer == "tensorforce":
                    pi = TensorforcePolicy(sess, action_low=env.gym.action_space.low[0], action_high=env.gym.action_space.high[0])
                elif trainer == "baselines":
                    pi = BaselinesPolicy(sess)
                else:
                    raise SystemExit("Unknown trainer ", trainer)

                execute_flight(env, 
                     pi, 
                     num_trials, 
                     flight_log, 
                    sp=sp)

    except Exception as e:
        print("exception=", e)
        traceback.print_tb(sys.exc_info()[2])
        if env:
            env.close()
        if exception_q:
            exception_q.put(e)
        else:
            raise e


    if env:
        env.close()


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

    def monitor(self, gym_id, num_trials, seed, evaluation_results_dir, graph, render, max_timesteps, incbounds=False, fixed=False, trainer=None):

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
        self.done_queue = self.get_immediate_subdirectories(evaluation_results_dir)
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

                log_dir = os.path.join(evaluation_results_dir, str(checkpoint_timestep) + "/")
                q = Queue()
                p = Process(target=evaluate, args=(
                    gym_id,
                    num_trials, 
                                                   seed, 
                                                   log_dir, 
                                                   graph, 
                                                   render, 
                                                   checkpoint_path,
                                                   q, 
                                                   fixed, 
                                                   trainer))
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
    parser.add_argument('aircraftconfig', help="File path of the aircraft SDF.")
    parser.add_argument('--gym-id', default="gymfc_beta-v2")
    parser.add_argument('--num-trials', type=int, default=1)
    parser.add_argument('--seed', help='RNG seed', type=int, default=17)
    parser.add_argument('--log-dir', type=str, default='./', help="Evaluation result directory")
    parser.add_argument('--graph', type=str, help="Required if using a neural controller (ie not PID), if directory is given looks for checkpoint otherwise specify PB file", default='./')
    parser.add_argument('--trainer', type=str, help="baselines or tensorforce")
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
        e.monitor(args.gym_id, args.num_trials, args.seed, args.log_dir, args.graph, args.render, args.max_timesteps, args.incbounds, args.fixed, trainer=args.trainer)

    elif args.sp:
        evaluate(args.gym_id, 
                 args.num_trials, 
                 args.seed, 
                 args.log_dir, 
                 args.graph, 
                 False, 
                 None, 
                 sp=args.sp, 
                 trainer=args.trainer)

    else:
        evaluate(args.gym_id, 
                 args.num_trials, 
                 args.seed, 
                 args.log_dir, 
                 args.graph, 
                 False, 
                 None, 
                 trainer=args.trainer)

