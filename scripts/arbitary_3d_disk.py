from matplotlib.patches import Circle
import jet_tools
import matplotlib
from matplotlib import pyplot as plt
from itertools import product
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import art3d
from mpl_toolkits.mplot3d import proj3d
import numpy as np


def rotation_matrix(v1, v2):
    """
    Calculates the rotation matrix that changes v1 into v2.
    """
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)
    cos_angle = np.dot(v1, v2)
    d = np.cross(v1, v2)
    sin_angle = np.linalg.norm(d)
    if sin_angle == 0:
        M = np.identity(3) if cos_angle > 0. else -np.identity(3)
    else:
        d /= sin_angle
        eye = np.eye(3)
        ddt = np.outer(d, d)
        skew = np.array([[0, d[2], -d[1]],
                         [-d[2], 0, d[0]],
                         [d[1], -d[0], 0]], dtype=np.float64)
        M = ddt + cos_angle * (eye - ddt) + sin_angle * skew
    return M


def pathpatch_2d_to_3d(pathpatch, normal='z'):
    """
    Transforms a 2D Patch to a 3D patch using the given normal vector.
    The patch is projected into they XY plane, rotated about the origin
    """
    if type(normal) is str:  # Translate strings to normal vectors
        index = "xyz".index(normal)
        normal = np.roll((1, 0, 0), index)
    path = pathpatch.get_path()  # Get the path and the associated transform
    trans = pathpatch.get_patch_transform()
    path = trans.transform_path(path)  # Apply the transform
    pathpatch.__class__ = art3d.PathPatch3D  # Change the class
    pathpatch._code3d = path.codes  # Copy the codes
    pathpatch._facecolor3d = pathpatch.get_facecolor  # Get the face color    
    verts = path.vertices  # Get the vertices in 2D
    M = rotation_matrix(normal, (0, 0, 1))  # Get the rotation matrix
    pathpatch._segment3d = np.array([np.dot(M, (x, y, 0)) for x, y in verts])


def pathpatch_translate(pathpatch, delta):
    """
    Translates the 3D pathpatch by the amount delta.
    """
    pathpatch._segment3d += delta


def equal_axis(ax, X, Y, Z):
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max()
    Xb = 0.5*max_range*np.mgrid[-1:2:2,-1:2:2,-1:2:2][0].flatten() + 0.5*(X.max()+X.min())
    Yb = 0.5*max_range*np.mgrid[-1:2:2,-1:2:2,-1:2:2][1].flatten() + 0.5*(Y.max()+Y.min())
    Zb = 0.5*max_range*np.mgrid[-1:2:2,-1:2:2,-1:2:2][2].flatten() + 0.5*(Z.max()+Z.min())
    # Comment or uncomment following both lines to test the fake bounding box:
    for xb, yb, zb in zip(Xb, Yb, Zb):
        ax.plot([xb], [yb], [zb], c=(0., 0., 0., 1.))


def put_on_barrel(pathpatch, px, py, pz, barrel_radius=0.5):
    # place py in z coord
    pathpatch_2d_to_3d(pathpatch, normal=(px, 0., py))
    ratio = barrel_radius/np.sqrt(px**2 + py**2)
    translation = np.array([px, pz, py])*ratio
    pathpatch_translate(pathpatch, translation)


def draw_barrel(ax, barrel_radius, barrel_length):
    phis = np.linspace(0., 2*np.pi, 100)
    ys = np.linspace(-barrel_length/2, barrel_length/2, 100)
    phi_grid, y_grid = np.meshgrid(phis, ys)
    x_grid = np.cos(phi_grid)*barrel_radius
    z_grid = np.sin(phi_grid)*barrel_radius
    ax.plot_surface(x_grid, y_grid, z_grid, color='gray', alpha=0.1)

    

def draw_event(pxs, pys, pzs, sizes, colours):
    pxs = np.array(pxs)
    pys = np.array(pys)
    pzs = np.array(pzs)/3.

    sizes = np.sqrt(sizes)
    ax = plt.axes(projection='3d')  # Create axes
    ax.set_proj_type('persp')
    ax.set_axis_off()

    barrel_radius = 30
    barrel_length = 120
    draw_barrel(ax, barrel_radius, barrel_length)
    #equal_axis(ax, pxs, pzs, pys)

    ax.axes.set_xlim3d(left=-barrel_length/2, right=barrel_length/2)
    ax.axes.set_ylim3d(bottom=-barrel_length/2, top=barrel_length/2)
    ax.axes.set_zlim3d(bottom=-barrel_length/2, top=barrel_length/2)
    for i in range(len(pxs)):
        p = Circle((0,0), sizes[i],
                   facecolor=colours[i], alpha=.9)
        ax.add_patch(p)
        put_on_barrel(p, pxs[i], pys[i], pzs[i], barrel_radius)


