This project contains the neccessary components to create a Neuroflight
firmware image for the NF1 quadcopter.

The project is organized as follows,


#Gym

Currently not used

#Training

The OpenAI gym environment for training.


#Digital Twin

Digital twin model and plugins

* To train, clone and install this [repo](https://github.com/wil3/openai-baseline/blob/master/baselines/ppo1/run_flightcontrol.py).
* In `trainer/scripts/neuroflight_arxiv_trainer/vars.sh` update sdf location to
  point to model sdf.
* Run `trainer/scripts/neuroflight_arxiv_trainer/run.sh`. 
Results will be placed in '../results' or alternatively change this location in
`./vars.sh`. Ultimately this ends up calling the [ppo1/run_flightcontrol.py](https://github.com/wil3/openai-baseline/blob/master/baselines/ppo1/run_flightcontrol.py).


# Instructions

1) The aircraft model is located at `digitaltwin/models/nf1/model.sdf` use this
full file path when executing the GymFC test scripts or initializing GymFC in
general.

2) Due to configuration changes an aircraft model must follow the following
directory structure:

```
model\_name/
  model.config
  model.sdf
  plugins/
    build/
```
The build directory must contain all the compiled plugins used by the aircraft
model. If you are using external plugins it is recommended to create soft links
to each .so file in the build directory.


