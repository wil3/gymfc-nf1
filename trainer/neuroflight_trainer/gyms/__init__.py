from gym.envs.registration import register
from neuroflight_trainer.gyms.states import *


register(
    id="gymfc-v1",
    entry_point='neuroflight_trainer.gyms.gymfcv1_port:GymFCPortEnv',
    kwargs={
        "max_rate": 300, 
        "max_sim_time": 30., 
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
         "command_time_off":[0.25, 1.0],
         "command_time_on":[0.25, 1.0],
    }
)

register(
    id="gymfc_step-v1",
    entry_point='neuroflight_trainer.gyms.step:StepEnv',
    kwargs={
        "max_rate": 300,
        #"state_fn":state_error_deltaerror_deltaomega,
        #"state_fn":state_degrees_error_deltaerror_deltaomega,
        "state_fn":state_degrees_error_deltaerror,
        #"state_fn":state_error_deltaerror_deltaomega,
        #"state_fn": state_degrees_error_deltaerror_q,
        "action_bounds":[-1, 1],
        "width":2.048,
        #"width":1.024,
        "max_sim_time": 4.608,
        "num_pulses": 3,
       #"aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1-iris-response/model.sdf",
    }
)
register(
    id="gymfc_step-v2",
    entry_point='neuroflight_trainer.gyms.step:StepEnv',
    kwargs={
        "max_rate": 100,
        #"state_fn":state_error_deltaerror_deltaomega,
        #"state_fn":state_degrees_error_deltaerror_deltaomega,
        "state_fn":state_degrees_error_deltaerror,
        #"state_fn":state_error_deltaerror_deltaomega,
        #"state_fn": state_degrees_error_deltaerror_q,
        "action_bounds":[-1, 1],
        "width":2.048,
        #"width":1.024,
        "max_sim_time": 4.608,
        "num_pulses": 3,
       #"aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
        #"aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1-iris-response/model.sdf",
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1-lessdrag/model.sdf",
    }
)
register(
    id="gymfc_continuous-v7",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousEnv',
    kwargs={
        "max_rate": 300,
        "action_bounds":[-1, 1],
        "state_fn":state_degrees_error_deltaerror,
        "max_sim_time": 5.12,
        "pulse_width":1.024,
        "version":1,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_delta-v1",
    entry_point='neuroflight_trainer.gyms.delta:DeltaEnv',
    kwargs={
        "max_rate": 800,
        "state_fn":state_error_deltaerror_y,
        "action_bounds":[-1, 1],
        "max_delta":0.1,
        "state_memory_size": 1,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_delta-v2",
    entry_point='neuroflight_trainer.gyms.delta:DeltaEnv',
    kwargs={
        "max_rate": 300,
        "state_fn":state_error_deltaerror_y_deltaomega,
        "action_bounds":[-1, 1],
        "max_delta":0.5,
        "state_memory_size": 1,
        "max_sim_time": 61.44,
        "pulse_width":2.048,
        "version":1,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_delta-v3",
    entry_point='neuroflight_trainer.gyms.delta:DeltaEnv',
    kwargs={
        "max_rate": 300,
        "state_fn":state_error_deltaerror_y_deltaomega,
        #"state_fn":state_error_deltaerror_y,
        "action_bounds":[-1, 1],
        "max_delta":0.1,
        "state_memory_size": 1,
        "max_sim_time": 61.44,
        "pulse_width":2.048,
        "version":3,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
register(
    id="gymfc_continuous-v1",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousEnv',
    kwargs={
        "max_rate": 300,
        "state_fn":state_degrees_error_deltaerror,
        #"state_fn":state_error_deltaerror_deltaomega,
        "action_bounds":[-1, 1],
        "max_sim_time": 5.12,
        "pulse_width":1.024,
        "version":1,
        #"aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1-iris-response/model.sdf",
    }
)

register(
    id="gymfc_continuous-v2",
    entry_point='neuroflight_trainer.gyms.continuous:ContinuousEnv',
    kwargs={
        "max_rate": 100,
        "state_fn":state_error_deltaerror_deltaomega,
        "action_bounds":[-1, 1],
        "max_sim_time": 61.44,
        "pulse_width":2.048,
        #"version":2,
        #"aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1-iris-response/model.sdf",
    }
)
"""
register(
    id="gymfc-v1",
    entry_point='neuroflight_trainer.gyms.gymfcv1_port:GymFCPortEnv',
    kwargs={
        "max_rate": 300,
        "state_fn":state_error_deltaerror_deltaomega,
        "action_bounds":[-1, 1],
        "max_sim_time": 61.44,
        "pulse_width":1.024,
        "version":2,
        "aircraft_config":"/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf",
    }
)
"""

