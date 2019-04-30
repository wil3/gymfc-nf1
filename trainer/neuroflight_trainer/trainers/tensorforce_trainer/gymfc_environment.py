
from neuroflight_trainer.gyms.neuroflight_continuous_random_commands import GyroErrorGyroDeltaErrorNoReturnToZeroEnv
from tensorforce.environments import Environment

class GymFCEnvironment(Environment):
    def __init__(self):
        self.env = GyroErrorGyroDeltaErrorNoReturnToZeroEnv( 
            omega_bounds,
            max_command_change,
            max_sim_time = max_sim_time, 
            aircraft_config = aircraft_config)

    def __str__(self):
        raise NotImplementedError

    def close(self):
        """
        Close environment. No other method calls possible afterwards.
        """
        self.env.close()

    def seed(self, seed):
        """
        Sets the random seed of the environment to the given value (current time, if seed=None).
        Naturally deterministic Environments (e.g. ALE or some gym Envs) don't have to implement this method.

        Args:
            seed (int): The seed to use for initializing the pseudo-random number generator (default=epoch time in sec).
        Returns: The actual seed (int) used OR None if Environment did not override this method (no seeding supported).
        """
        return self.env.seed(seed)

    def reset(self):
        """
        Reset environment and setup for new episode.

        Returns:
            initial state of reset environment.
        """
        self.env.reset()

    def execute(self, action):
        """
        Executes action, observes next state(s) and reward.

        Args:
            actions: Actions to execute.

        Returns:
            Tuple of (next state, bool indicating terminal, reward)
        """
        
        state, reward, done, info = self.env.step(action)
        return state, done, reward

    @property
    def states(self):
        """
        Return the state space. Might include subdicts if multiple states are 
        available simultaneously.

        Returns:
            States specification, with the following attributes
                (required):
                - type: one of 'bool', 'int', 'float' (default: 'float').
                - shape: integer, or list/tuple of integers (required).
        """
        return dict(type='float', shape=space.low.shape,
                    min_value=np.float32(space.low[0]),
                    max_value=np.float32(space.high[0]))

    @property
    def actions(self):
        """
        Return the action space. Might include subdicts if multiple actions are 
        available simultaneously.

        Returns:
            actions (spec, or dict of specs): Actions specification, with the following attributes
                (required):
                - type: one of 'bool', 'int', 'float' (required).
                - shape: integer, or list/tuple of integers (default: []).
                - num_actions: integer (required if type == 'int').
                - min_value and max_value: float (optional if type == 'float', default: none).
        """
        return dict(type='float', shape=space.low.shape,
                    min_value=np.float32(space.low[0]),
                    max_value=np.float32(space.high[0]))
