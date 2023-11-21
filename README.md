This project contains the neccessary components to create a Neuroflight
firmware image for the NF1 quadcopter.

The project is organized as follows,


# Gym

Currently not used

# Training

The OpenAI gym environment for training.


# Digital Twin

Digital twin model and plugins

* To train, clone and install this [repo](https://github.com/wil3/openai-baseline/blob/master/baselines/ppo1/run_flightcontrol.py).
* In `trainer/scripts/neuroflight_arxiv_trainer/vars.sh` update sdf location to
  point to model sdf.
* Run `trainer/scripts/neuroflight_arxiv_trainer/run.sh`. 
Results will be placed in '../results' or alternatively change this location in
`./vars.sh`. Ultimately this ends up calling the [ppo1/run_flightcontrol.py](https://github.com/wil3/openai-baseline/blob/master/baselines/ppo1/run_flightcontrol.py).


# Instructions

1) At a minimum this repo depends on,

* https://github.com/wil3/gymfc/tree/dev-px4-motor-model
* https://github.com/wil3/gymfc-aircraft-plugins

You must also select a RL library for training such as,
* https://github.com/wil3/openai-baseline
* https://github.com/wil3/tensorforce/tree/feature/graph_extraction

2) Create a virtual environment here at the root `python3 -m venv env` install dependencies,
`pip3 install -r requirements.txt` and then manually install repos above. 

3) Follow instructions to build plugins for gymfc and gymfc-aircraft-plugins


4) An aircraft model must follow the following
directory structure:

```
nf1
  model.config
  model.sdf
  plugins/
    build/
```
The build directory must contain all the compiled plugins used by the aircraft
model. This repo uses the gymfc-aircraft-plugin plugins so these must be linked to the build directory.

To do this, execute the following commands in `digitaltwin/models/nf1/plugins/build` directory.  
```
ln -s path/to/gymfc-aircraft-plugins/build/libgazebo_imu_plugin.so libgazebo_imu_plugin.so
ln -s path/to/gymfc-aircraft-plugins/build/libgazebo_motor_model.so libgazebo_motor_model.so
```

5) The aircraft model is located at `digitaltwin/models/nf1/model.sdf` use this
full file path when executing the GymFC test scripts or initializing GymFC in
general.


# Additional Notes

Total weight in SDF of NF1 is 391 grams.
