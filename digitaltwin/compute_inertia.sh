TEMPLATE_DIR=/home/wil/workspace/gymfc-digitaltwin-nf1/digitaltwin/models/nf1
CFG=$TEMPLATE_DIR/aircraft.json
python3 compute_inertia.py --template-dir $TEMPLATE_DIR  --aircraft-config $CFG
