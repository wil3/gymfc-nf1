from gym.envs.registration import register
from neuroflight_trainer.gyms.states import *

"""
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
"""

register(
    id="gymfc-v1",
    entry_point='neuroflight_trainer.gyms.neuroflight_arxiv_trainer:GyroErrorGyroDeltaErrorEnv',
    kwargs={
        "omega_bounds": [-300, 300], 
        "max_sim_time": 30., 
         "command_time_off":[1, 2.0],
         "command_time_on":[1, 2.0],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)



register(
    id="gymfc-v2",
    entry_point='neuroflight_trainer.gyms.neuroflight_continuous_random_commands:GyroErrorGyroDeltaErrorNoReturnToZeroEnv',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_command_change": 200,
        "max_sim_time": 30., 
        "command_time_range": [0.5, 2.0],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)

register(
    id="gymfc_beta-v2",
    entry_point='neuroflight_trainer.gyms.neuroflight_continuous_random_commands:GyroErrorGyroDeltaErrorNoReturnToZeroEnv',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_command_change": 200,
        "max_sim_time": 30., 
        "command_time_range": [0.5, 2.0],
        "action_bounds":[0, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)

register(
    id="gymfc_gaussian-v2",
    entry_point='neuroflight_trainer.gyms.neuroflight_continuous_random_commands:GyroErrorGyroDeltaErrorNoReturnToZeroEnv',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_command_change": 200,
        "max_sim_time": 30., 
        "command_time_range": [0.5, 2.0],
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)

register(
    id="gymfc_ref-v2",
    entry_point='neuroflight_trainer.gyms.gymfc_ref:ReferenceModel',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_command_change": 200,
        "max_sim_time": 30., 
        "command_time_range": [0.5, 2.0],
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)

register(
    id="gymfc_step_e_de-v1",
    entry_point='neuroflight_trainer.gyms.step:StepEnv',
    kwargs={
        "max_rate": 1200,
        "state_fn": state_error_deltaerror,
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_step_e-q-v1",
    entry_point='neuroflight_trainer.gyms.step:StepEnv',
    kwargs={
        "max_rate": 1200,
        "action_bounds":[-1, 1],
        "state_fn": state_error_quat,
        "num_inputs":7,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_delta_e_de-v1",
    entry_point='neuroflight_trainer.gyms.delta:DeltaEnv',
    kwargs={
        "max_rate": 800,
        "state_fn": state_error_deltaerror_y,
        "action_bounds":[-1, 1],
        "num_inputs":10,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_delta_e_motor-v1",
    entry_point='neuroflight_trainer.gyms.delta:DeltaEnv',
    kwargs={
        "max_rate": 1200,
        "state_fn": state_error_motor,
        "action_bounds":[-1, 1],
        "num_inputs":7,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_iter_e-de-v1",
    entry_point='neuroflight_trainer.gyms.iter:IterativeErrDeltaErrEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_iter_e-q-v1",
    entry_point='neuroflight_trainer.gyms.iter:IterativeEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "state_fn": state_error_quat,
        "num_inputs":7,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_step_e-de-rpm-v1",
    entry_point='neuroflight_trainer.gyms.step:StepErrDeltaErMotorEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_ramp_e-de-v1",
    entry_point='neuroflight_trainer.gyms.ramp:RampErrDeltaErrEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_continuous_e-de-v1",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "max_rate":800,
        "pulse_width": 2,
        "state_fn": state_error_deltaerror,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_continuous_e-q-v1",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "max_rate":500,
        "pulse_width": 2,
        "state_fn": state_error_quat,
        "num_inputs":7,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_continuous_e-motor-v1",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousErrMotorEnv',
    kwargs={
        "action_bounds":[-1, 1],
        "max_rate":300,
        "pulse_width": 2,
        "num_inputs":7,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_continuous_e-de-v2",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousErrDeltaErrEnv2',
    kwargs={
        "action_bounds":[-1, 1],
        "pulse_width": 1,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)


register(
    id="gymfc_step_motor-v1",
    entry_point='neuroflight_trainer.gyms.step:StepMotorEnv',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_sim_time": 4., 
        "command_time_range": [0.5, 2.0],
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_step_motor_clipped-v1",
    entry_point='neuroflight_trainer.gyms.step:StepMotorClippedEnv',
    kwargs={
        "omega_bounds": [-800, 800], 
        "max_sim_time": 4., 
        "command_time_range": [0.5, 2.0],
        "action_bounds":[-1, 1],
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)


