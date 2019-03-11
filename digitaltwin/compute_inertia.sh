STL="/home/wil/workspace/gymfc-digitaltwin-nf1/digitaltwin/models/nf1/meshes/battery_tattu_rline_1550mah.stl"
echo "Battery"
python3 compute_inertia.py --stl $STL --mass 0.194 --length_scale 0.001

echo "Motor"
STL="/home/wil/workspace/gymfc-digitaltwin-nf1/digitaltwin/models/nf1/meshes/motor_hyperlite_2204_2522.stl"
python3 compute_inertia.py --stl $STL --mass 0.02 --length_scale 0.001
