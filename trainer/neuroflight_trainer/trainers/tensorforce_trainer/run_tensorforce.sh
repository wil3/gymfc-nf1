
RESULT_HOME=/home/wil/workspace/buflightdev/training_results
CHECKPOINTS="$RESULT_HOME/checkpoints"
TENSORBOARD="$RESULT_HOME/tensorboard"
CONFIG_HOME=/home/wil/workspace/gymfc-nf1/trainer/neuroflight_trainer/trainers/tensorforce_trainer/configs
SDF="/home/wil/workspace/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
AGENT="$CONFIG_HOME/agent.json"
NETWORK="$CONFIG_HOME/network.json"
TIMESTEPS=10000000
python3 train_gymfc.py $SDF -a $AGENT -n $NETWORK --timesteps=$TIMESTEPS --checkpoint-directory=$CHECKPOINTS --tensorboard-directory=$TENSORBOARD
