#CHECKPOINT=$2
#TRIAL_NAME=$1
#INPUT=/data/wil/projects/gymfc/training/results/${TRIAL_NAME}/validation/${CHECKPOINT}
BASE=/data/wil/projects/gymfc/training/results
paths=("$@")

inputs=""
for p in ${paths[@]}; do 
    inputs+="$BASE/$p "
    echo "$BASE/$p"
done
python3 task_plotter.py $inputs --filename="trial-0.csv" 
