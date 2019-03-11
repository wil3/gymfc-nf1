import numpy as np
import stl
from stl import mesh
import argparse
import os
"""
For a SDF file we need,
* CoG
* Mass
* Inertia
* Bounding box (for collision)

Resources:
http://gazebosim.org/tutorials?tut=inertia
http://answers.gazebosim.org/question/18701/how-do-i-get-the-inertia-tensor-of-a-link-using-its-actual-density/
https://answers.ros.org/question/237421/calculating-inertial-matrix-for-gazebo/
"""

# find the max dimensions, so we can know the bounding box, getting the height,
# width, length (because these are the step size)...
def find_mins_maxs(obj):
    # This output matches that of meshlab
    minx = maxx = miny = maxy = minz = maxz = None
    for p in obj.points:
        # p contains (x, y, z)
        if minx is None:
            minx = p[stl.Dimension.X]
            maxx = p[stl.Dimension.X]
            miny = p[stl.Dimension.Y]
            maxy = p[stl.Dimension.Y]
            minz = p[stl.Dimension.Z]
            maxz = p[stl.Dimension.Z]
        else:
            maxx = max(p[stl.Dimension.X], maxx)
            minx = min(p[stl.Dimension.X], minx)
            maxy = max(p[stl.Dimension.Y], maxy)
            miny = min(p[stl.Dimension.Y], miny)
            maxz = max(p[stl.Dimension.Z], maxz)
            minz = min(p[stl.Dimension.Z], minz)
    return minx, maxx, miny, maxy, minz, maxz

def sdf_cog(cog):
    print ("<pose>{0:f} {1:f} {2:f}</pose>".format(*cog))

def sdf_inertia(i):
    """ SDF assumes symmetric inertia matrix so only 6 above-diagonal elements
    are used """
    print ("<inertia>\n\t<ixx>{0:f}</ixx>\n\t<ixy>{1:f}</ixy>\n\t<ixz>{2:f}</ixz>\n\t<iyy>{3:f}</iyy>\n\t<iyz>{4:f}</iyz>\n\t<izz>{5:f}</izz>\n</inertia>".format(*i[0,:], i[1,1], i[1,2], i[2,2]))


def main(stl_file, scale, mass):
    obj = mesh.Mesh.from_file(stl_file)
    volume, cog, inertia = obj.get_mass_properties()

    print ("M={}Kg".format(mass))
    density = mass/volume
    print ("Density ", density)

    i = inertia * np.power(scale, 2) * density
    #i = inertia  * mass/volume
    print("Volume                                  = {0}".format(volume))
    print("Position of the center of gravity (COG) = {0}".format(cog))
    print("Scaled: Position of the center of gravity (COG) = {0}".format(cog * scale))

    # '{0:f}'.format
    print("Inertia matrix at expressed at the COG  = {0}".format(i[0,:]))
    print("                                          {0}".format(i[1,:]))
    print("                                          {0}".format(i[2,:]))
    
    print ("Before Scaling, ")
    print("Inertia matrix at expressed at the COG  = {0}".format(inertia[0,:]))
    print("                                          {0}".format(inertia[1,:]))
    print("                                          {0}".format(inertia[2,:]))

    # Compute the bounding box
    minx, maxx, miny, maxy, minz, maxz = find_mins_maxs(obj)
    w = (maxx - minx) * scale
    l = (maxy - miny) * scale
    h = (maxz - minz) * scale

    print ("Bounding box")
    print ("w={}m l={}m h={}m".format(w,l,h))

    print ("----------------------")
    sdf_cog(cog*scale)
    sdf_inertia(i)

def main2(stl_file, scale, mass):
    import trimesh
    _mesh = trimesh.load_mesh(stl_file)
    print (_mesh.moment_inertia)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Compute inertia properties for SDF.")
    parser.add_argument('--length_scale', help="", type=float, default=1)
    parser.add_argument('--stl', help="Absolute file path of the STL file")
    parser.add_argument('--mass', type=float,  help="Mass of the object in Kg")

    args = parser.parse_args()

    
    main(args.stl, args.length_scale, args.mass)


