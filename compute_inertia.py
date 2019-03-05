import numpy as np
import stl
from stl import mesh

# find the max dimensions, so we can know the bounding box, getting the height,
# width, length (because these are the step size)...
def find_mins_maxs(obj):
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

#obj = mesh.Mesh.from_file('models/nf1/meshes/frame_floss2.stl')
obj = mesh.Mesh.from_file("/home/wil/workspace/gazebo_models/brick_box_3x1x3/meshes/simple_box.stl")
volume, cog, inertia = obj.get_mass_properties()

mass = 0.0122

scale = 0.001
#* np.power(scale, 2)
#i = inertia  * mass/volume
i = inertia
print("Volume                                  = {0}".format(volume))
print("Position of the center of gravity (COG) = {0}".format(cog))


print("Inertia matrix at expressed at the COG  = {0}".format(i[0,:]))
print("                                          {0}".format(i[1,:]))
print("                                          {0}".format(i[2,:]))

# Compute the bounding box
minx, maxx, miny, maxy, minz, maxz = find_mins_maxs(obj)
w = maxx - minx
l = maxy - miny
h = maxz - minz

print ("W=", w, " l=", l, " h=", h)

