source ./train.sh 
source ./vars.sh


train $alg $output_dir $output_dir_suffix \
    $num_trials \
    $max_training_steps $env "${ckpt}" ${ckpt_freq} $stepsize $schedule $batchsize $horizon $epochs $sdf
