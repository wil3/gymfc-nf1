from gymfc.envs.fc_env import FlightControlEnv
import numpy as np

class PIDEnv(FlightControlEnv):
    """ Define an environment for evaluating a PID controller """

    def __init__(self, max_sim_time = 5, rate_bounds=[], unit_conversion_fn=None):
        self.ob = None
        self.desired_rate = None
        self.max_sim_time = max_sim_time
        self.rate_bounds = rate_bounds
        self.unit_conversion_fn = unit_conversion_fn
        # Note: Excluding action/state space because we dont need it
        super(PIDEnv, self).__init__()

    def on_observation(self, ob):
        if self.unit_conversion_fn:
            self.ob = np.array(list(map(self.unit_conversion_fn, ob)))
        else:
            self.ob = ob

    def on_reset(self):
        self.desired_rate = self.np_random.uniform(self.rate_bounds[0], self.rate_bounds[1], size=3)
        #self.desired_rate = np.array([50, 0, 0]) 

    def is_done(self):
        return self.sim_time > self.max_sim_time

    def state(self):
        return self.ob

    def desired_state(self):
        return self.desired_rate

    def reward(self):
        return 0;

