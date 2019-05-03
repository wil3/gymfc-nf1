
RESULTS=/data/wil/projects/gymfc/training/results

COMMIT=$(git describe --always)
DATE_WITH_TIME=`date "+%Y%m%d-%H%M%S"`

RESULT_DIR_NAME="tensorforce-${COMMIT}_${DATE_WITH_TIME}"

RESULT_HOME=$RESULTS/$RESULT_DIR_NAME
mkdir $RESULT_HOME

CHECKPOINTS="$RESULT_HOME/checkpoints"
TENSORBOARD="$RESULT_HOME/tensorboard"
CONFIG_HOME=/data/wil/projects/gymfc/training/software/gymfc-nf1/trainer/neuroflight_trainer/trainers/tensorforce_trainer/configs
SDF="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
AGENT="$CONFIG_HOME/agent.json"
NETWORK="$CONFIG_HOME/network.json"
TIMESTEPS=10000000

python3 train_gymfc.py $SDF -a $AGENT -n $NETWORK --timesteps=$TIMESTEPS --checkpoint-directory=$CHECKPOINTS --tensorboard-directory=$TENSORBOARD
