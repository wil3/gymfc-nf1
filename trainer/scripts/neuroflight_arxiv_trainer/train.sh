train(){
    # On this machine if the GPU is requested in parellel it does not have the memor yto do so so for CPU
    export CUDA_VISIBLE_DEVICES=""
	# The control algorithm to train and evaluate
	alg=$1
	# Where the results will be placed
	output_dir=$2
	# An optional suffix for the output directory to include details
	# of the parameters used
	output_dir_suffix=$3
	num_trials=$4
	max_training_steps=$5
    target_env=$6
    last_checkpoint=$7
    ckpt_freq=${8}

    stepsize=${9}
    schedule=${10}

    batchsize=${11}
    horizon=${12}
    epochs=${13}

	echo "Parameter Summary"
	echo "Alg=$alg"
    echo "Output dir=$output_dir"
    echo "Output dir suffix=$output_dir_suffix"
    echo "Max training steps=$max_training_steps"
    echo "Num evaluations=$num_trials"
    echo "Env=$target_env"
    echo "Checkpoint='$last_checkpoint'"
    echo "Checkpoint frequency=$ckpt_freq"
    echo "Stepsize=$stepsize"
    echo "Schedule=$schedule"
    echo "Batch size=$batchsize"
    echo "Horizon=$horizon"
    echo "Epochs=$epochs"

    envs=("$target_env") 

	dir_name=alg_${alg}
	model_home=${output_dir}/${dir_name}${output_dir_suffix}
	trials_dir=${model_home}/trials
	mkdir -p ${trials_dir}

	# Use a counter file for each trial
	# If it doesnt exist then create it
	counter_filename="counter.txt"
	counter_file=${model_home}/${counter_filename}
	if [ ! -f $counter_file ]; then
		echo "Counter file not found, creating"
		echo "0" > $counter_file
	fi
	count=`cat $counter_file`
	echo "Current count is $count"

	trap "echo Exited!; exit;" SIGINT SIGTERM

	while [[ $count -lt ${num_trials} ]]
	do
		# Set up the directory where the single trial will be saved
		trial_dir=${trials_dir}/$count
		mkdir -p $trial_dir
		#####################################
		# Training involves multiple stages
		#####################################
		for env in "${envs[@]}"
		do
            training_dir=${trial_dir}/${env}

			mkdir -p $training_dir
            checkpoint_dir=${training_dir}/checkpoints

            export OPENAI_LOGDIR=${training_dir}/logs
            mkdir -p ${training_dir}/eval

            echo "Training in environment $env"
            # First train
            if [ -z "${last_checkpoint}" ];
            then
                echo "No checkpoint given, starting fresh"
                python3 -m baselines.ppo1.run_flightcontrol \
                 --ckpt-dir=$checkpoint_dir \
                 --num-timesteps=$max_training_steps \
                 --ckpt-freq=$ckpt_freq \
                 --stepsize=$stepsize \
                 --schedule=$schedule \
                 --horizon=$horizon \
                 --batchsize=$batchsize \
                 --seed=$count \
                 --flight-log-dir=${training_dir}/model-progress \
                 --epochs=$epochs \
                 $env
            else
                echo "Restoring checkpoint $last_checkpoint"
                # Continuoue from the last
                #--flight-log-dir=${training_dir}/model-progress \
                python3 -m baselines.ppo1.run_flightcontrol \
                 --ckpt-dir=$checkpoint_dir \
                 --num-timesteps=$max_training_steps \
                 --restore-dir=$last_checkpoint \
                 --ckpt-freq=$ckpt_freq \
                 --stepsize=$stepsize \
                 --schedule=$schedule \
                 --seed=$count \
                 $env
            fi 
		done # Done with each environment

		((count++))
		echo $count > $counter_file
	done
} # End train_and_eval
