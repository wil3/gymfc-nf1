# For debugging 
source /usr/share/gazebo-9/setup.sh
MODEL_HOME=/home/wil/workspace/gymfc-digitaltwin-solo/models
export GAZEBO_MODEL_PATH=${PWD}/models:${MODEL_HOME}:${GAZEBO_MODEL_PATH}
export GAZEBO_RESOURCE_PATH=${PWD}/worlds:${GAZEBO_RESOURCE_PATH}
export GAZEBO_MODEL_DATABASE_URI=
export GAZEBO_PLUGIN_PATH=/home/wil/workspace/gymfc-aircraft-plugins/build:${GAZEBO_PLUGIN_PATH}
#gazebo --verbose ${PWD}/worlds/attitude-iris.world
gazebo  --verbose ${PWD}/worlds/test_assemble_solo.world
