
RESULTS_DIR=/home/wil/workspace/buflightdev/results
SDF="~/workspace/gymfc-nf1/digitaltwin/models/nf1/model.sdf"
NUM_TRIALS=1
GYM="gymfc_step_e-de-v1"
python3 checkpoint_validator.py $SDF --gym-id=$GYM --log-dir=$RESULTS_DIR  --num-trials=$NUM_TRIALS --trainer="pid" --sp 300 300 300 
