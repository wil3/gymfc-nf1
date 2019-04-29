from gym.envs.registration import register

default_kwargs = {
}

aircraft_config=""

for sigma in range(10):
    episodic_kwargs = {
        "omega_bounds": [-300,300],
        "world": "attitude-iris.world",
        "max_sim_time": 30.,
        "noisefree":False,
        "sigma":sigma,
        "command_time":0.,
         "command_time_off":[0.25, 1.0],
         "command_time_on":[0.25, 1.0],
        "aircraft_config":aircraft_config
        }
    id = 'AttFcGyroErrorGyroDeltaError-Noise{}_M4_Ep-v0'.format(sigma)
    register(
        id=id,
        entry_point='neuroflight_trainer.neuroflight_arxiv_trainer:GyroErrorGyroDeltaErrorEnv',
        kwargs=episodic_kwargs)


