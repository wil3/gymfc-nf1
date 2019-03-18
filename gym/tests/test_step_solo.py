import argparse
import time
import math
import numpy as np 
from gymfc_envs.envs.pidenv import PIDEnv
from gymfc_envs.policies.pid_policy import PIDPolicy
from gymfc_envs.analysis.plotter import plot_step_response



def run_policy(env, pi):
    actuals = []
    desireds = []
    ts = []
    pi.reset()
    state = env.reset()
    start_time = time.time()
    while True:
        desired = env.desired_state()
        actual = state 
        # PID only needs to calculate error between desired and actual y_e
        ac = pi.action([], env.sim_time, desired, actual)
        state, _, done, _ = env.step(ac)
        ts.append(env.sim_time)
        actuals.append(actual)
        desireds.append(desired)
        if done:
            break
    env.close()
    lapse = time.time() - start_time
    print ("Lapse time = ", lapse)
    print ("Rate steps/s = ", len(ts)/lapse)
    return ts, desireds, actuals

def main(seed):
    # Note the Solo digital twin returns angular velocity observations in rad/s while the 
    # PID controller, ported from Betaflight expects degrees/s thus we must pass in 
    # a unit conversion fn. 
    #
    # In practice the digital twin units should match that of the controller.
    env = PIDEnv(max_sim_time=5, rate_bounds=[-100, 100], unit_conversion_fn=math.degrees)
    env.seed(seed)
    # PID tune, far from optimal, example only don't use for benchmarking
    solo_pi = PIDPolicy([0.3, 1.2, 0.005], [0.3, 1.2, 0.005], [0.3, 1.2, 0.0])
    t, desireds, actuals = run_policy(env, solo_pi)
    title = "Solo Step Response for RPY={}".format(env.desired_state())
    plot_step_response(np.array(t), np.array(desireds), np.array(actuals), title=title, units="deg/s")

if __name__ == "__main__":

    parser = argparse.ArgumentParser("Test step response of Solo quadcopter with PID controller")
    parser.add_argument('--seed', help='RNG seed', type=int, default=17)
    args = parser.parse_args()
    main(args.seed)
