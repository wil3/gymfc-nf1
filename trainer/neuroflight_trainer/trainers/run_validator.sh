TRIAL_NAME=$1

RESULTS_DIR=/data/wil/projects/gymfc/training/results
TRIAL_DIR=${RESULTS_DIR}/${TRIAL_NAME}
GRAPH_DIR=$TRIAL_DIR/checkpoints
VALIDATION_RESULTS_DIR="$TRIAL_DIR/validation"
mkdir -p $VALIDATION_RESULTS_DIR

SDF="/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
NUM_TRIALS=5
#GYM="gymfc_continuous_e-de-v1"
GYM="gymfc_step_e-de-v1"
#GYM="gymfc-v1"
#GYM="gymfc_ref2-v2"
#GYM="gymfc_ref_beta-v2"

python3 checkpoint_validator.py $SDF --gym-id=$GYM --monitor --log-dir=$VALIDATION_RESULTS_DIR --graph=$GRAPH_DIR --max-timesteps=10000000 --num-trials=$NUM_TRIALS --trainer $2
