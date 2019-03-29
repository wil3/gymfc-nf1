
output_dir=../results

sdf=/home/wil/workspace/gymfc-nf1/digitaltwin/models/nf1/model.sdf

noise=5
env="AttFcGyroErrorGyroDeltaError-Noise${noise}_M4_Ep-v0"

num_trials=3
max_training_steps=10000000
alg=ppo
ckpt=""
ckpt_freq=100000

stepsize=0.0001
schedule=linear

#Number of timesteps for the trajectory
horizon=500
# Collect this many
# OpenAI baselines 
#batch size has a constrain that must be less
# than the horizon? 
batchsize=32
#batchsize=32
# Optimize this many times
epochs=10

output_dir_suffix="-${stepsize}_${schedule}_${horizon}horizon-${batchsize}batchsize-${epochs}epoch-${noise}sigma-300alpha-0.5beta"
