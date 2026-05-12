import numpy as np
import scipy.spatial
import laspy
import tqdm

import rerun as rr
from utils import *


class Particle:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

        self.z_prev = z
        self.is_movable = True
        self.closest_point = None

    def move(self, diff):
        """
        used to update the position of the particle and save
        previous height in z_prev

        By default, we move upwards -> z + diff
        :param diff:
        :return:
        """
        if not self.is_movable:
            print("Particle not movable")
            return

        self.z = self.z + diff

    def apply_gravity(self, v):
        """
        As described in the book we define an arbitrary first
        displacement vector - the gravity (pointing downwards)
        -> Pzprev = z0 + displacement (as in the book), or
        -> z_prev = z + v (as in this implementation)
        :param v: (float) 1D - we only care about movement in z
        :return: None
        """
        self.z_prev = self.z + v


class Cloth:
    def __init__(self, pts, resolution, tension, buffer, offset):
        """
        Represents a cloth surface made of connected particles (grid).
        It is initialized above the point cloud.
        :param pts: (np.array) The already inverted point cloud
        :param resolution: (int) The grid spacing of the cloth
        :param tension: (float ~0.2 - 1.0) Scale factor for the rigidity/ tension of the cloth
        :param buffer: (int) Margin of particles extending the cloth beyond the point cloud bounds
        :param offset: (float) The vertical offset of the cloth above heighest point
        """
        self.pts = pts
        self.res = resolution
        self.buffer = buffer
        self.offset = offset
        self.tension = tension  # somewhere between 0.2 and 1.0

        # the grid (row, col) that is filled with Particle objects
        self.grid = None

    def place_particles(self):
        """
        After the cloth is initialized, the particles are placed on a regular grid.

        We extend the particles beyond the bounds of the point cloud, as in CloudCompare CSF algorithm.
        :return: None
        """
        # calculate bounds of point cloud
        x_min, x_max = self.pts[:, 0].min(), self.pts[:, 0].max()
        y_min, y_max = self.pts[:, 1].min(), self.pts[:, 1].max()
        z_min, z_max = self.pts[:, 2].min(), self.pts[:, 2].max()

        width, depth = x_max - x_min, y_max - y_min

        # find xy center, used to place particles symmetrically, starting from center
        x_center, y_center = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)

        # initial vertical position of the particles
        pos_z = z_max + self.offset

        # determine the gird size (cols, rows) based on resolution and point cloud bounds and add buffer.
        num_cols = int(width / self.res) + (2 * self.buffer)
        num_rows = int(depth / self.res) + (2 * self.buffer)

        grid = []  # shape: list[list[Particle]]

        # iterate through cloth and place particles
        for i in range(num_rows):
            row = []
            for j in range(num_cols):
                # calculate offset from center for current particle
                x_offset = (j - (num_cols - 1) / 2) * self.res
                y_offset = (i - (num_rows - 1) / 2) * self.res

                pos_x = x_center + x_offset
                pos_y = y_center + y_offset

                # create object Particle at position xyz
                p = Particle(pos_x, pos_y, pos_z)

                row.append(p)  # List(p, p, p, ...)
            grid.append(row)  # List(List(p, p, p, ...))

        # convert list to numpy array and save as grid in object class Cloth
        self.grid = np.array(grid, dtype=object)

    def simulate_physics(self, csf_g, csf_iter, csf_ezmax, viz):
        """
        Simulate the cloth physics (internal and external forces) under
        gravity (displacement vector). Applied to particles and their neighbours
        for a defined number of iterations or until all particles move less than
        a defined threshold.

        :param csf_iter: CSF maximum iterations
        :param csf_ezmax: CSF tolerance espilon_zmax to stop the iterations if the displacement of all particles is less than e_zmax
        :param csf_g: CSF gravity
        :return: None
        """
        if self.grid is None:
            print("No particles found.")
            exit()

        # IMPORTANT: we want to find the closest elevation point to
        # a particle in 2D space (x,y) - not in 3D space!
        xy_pts = self.pts[:, :2]
        pts_kdtr = scipy.spatial.KDTree(xy_pts)

        rows, cols = self.grid.shape

        # Iterate through all particles - find their closest ground point
        # and add it to the particle object. Also apply gravity to particle.
        for r in range(rows):
            for c in range(cols):
                p = self.grid[r, c]

                # TODO: more sophisticated method: This one will assign closest 2d point. However for areas with canal & trees above, this might find the closest point being a tree-point. His z-value will be completely off!
                # TODO: so maybe also check its direct 3d distance to that closest point. if it is very large(a tree-point), while the second or third closest point(a ground-point) might be much closer
                # Query the closest point in xy. Returns distance(list) and index(list)
                # k=1 -> only return first/ closest result
                dd, ii = pts_kdtr.query([[p.x, p.y]], k=1)
                closest = self.pts[ii]

                # save the closest point in particle object
                p.closest_point = closest

                # initial gravity step. It controls the falling speed (step size)
                #  --csf_g CSF gravity, a high value might lead to overshooting
                #  (e.g. "stepping" far below the ground)
                gravity = csf_g  # default 0.5
                p.apply_gravity(gravity)

        # initialize max_disp with large value to pass first while loop
        max_disp = float('inf')
        max_iter = csf_iter  # default 75
        iteration = 0

        # iteratively apply external and internal forces until max iterations or epsilon z max is reached
        while max_iter > iteration and max_disp > csf_ezmax:  # ezmax default 0.05
            # reset max_disp to 0
            max_disp = 0.0

            # apply external force to all particles
            for r in range(rows):
                for c in range(cols):
                    p = self.grid[r, c]

                    if not p.is_movable:  # particle unmovable -> continue & set previous z to current z
                        p.z_prev = p.z
                        continue

                    # EXTERNAL FORCE (as in the book)
                    tmp = p.z
                    p.z = (p.z - p.z_prev) + p.z
                    p.z_prev = tmp

                    # if particle has reached ground, make it static
                    if p.z <= p.closest_point[0][2]:
                        p.is_movable = False
                        # we snap the particle to the ground (elevation of closest point)
                        p.z = p.closest_point[0][2]

            # apply internal forces to all particles
            for r in range(rows):
                for c in range(cols):
                    p = self.grid[r, c]

                    # INTERNAL FORCE
                    # Note: we only process right and bottom neighbours, to
                    # avoid applying double the forces
                    if c + 1 < cols:
                        n2_r = self.grid[r, c + 1]  # right neighbour
                        self.apply_internal_force(p, n2_r)

                    if r + 1 < rows:
                        n4_btm = self.grid[r + 1, c]  # bottom neighbour
                        self.apply_internal_force(p, n4_btm)

            # as in the book Line 19: if (p_zcur - p_zprev) > delta_z -> stop
            # So we calculate the largest displacement vector of this iteration
            # and overwrite max_disp, which will then be used in the while statement
            for r in range(rows):
                for c in range(cols):
                    p = self.grid[r, c]

                    cur_displacement = abs(p.z - p.z_prev)

                    # we want to find the max displacement vector in this iteration
                    if cur_displacement > max_disp:
                        max_disp = cur_displacement

            if max_disp < csf_ezmax: print(f"CLOTH SIMULATION STOPPED AT {iteration}"
                                           f"ITERATIONS - EZMAX THRESHOLD REACHED")
            if viz: self.viz_particle(id=iteration)
            iteration += 1

    def apply_internal_force(self, particle, neighbour):
        """
        Applies the internal forces to particle and neighbour

        :param particle: current particle
        :param neighbour: current neighbour of particle
        :return: None
        """

        # elevation difference
        diff_z = neighbour.z - particle.z

        # The tension scale factor dictates the
        # tension/ rigidity in the cloth. A low factor (0.8) means the particle
        # will move more during a single iteration -> the tension is reduced.

        # the tension parameter (self.tension) is used for adjusting the tension
        # scale (tension_scale) and therefore scaling the internal
        # displacement vector (v)
        tension_scale = 0.5 * self.tension
        v = diff_z * tension_scale

        # CASE: both unmovable
        if not neighbour.is_movable and not particle.is_movable:
            return

        # CASE: neighbour unmovable, particle movable -> only particle moved towards neighbour
        if not neighbour.is_movable and particle.is_movable:
            particle.move(v)

        # CASE: neighbour movable, particle movable -> both will try to move towards each other to the same height
        if neighbour.is_movable and particle.is_movable:
            particle.move(v)
            neighbour.move(-v)

        # CASE: neighbour unmovable, particle movable
        if neighbour.is_movable and not particle.is_movable:
            neighbour.move(-v)

    def classify(self, csf_eg):
        """
        Classifies each point of the point cloud as ground or non-ground based
        on its vertical distance to the cloth.

        For each point, it performs the following steps:
        1. Find out in which cell the point belongs to. That way we get
           the four nearest particles (that form this cell).
        2. We can find out the height of the cloth the xy-coordinates of this
           point using Bilinear Interpolation. The 4 nearest particles correspond
           to the corner heights.
        3. Compare the point's actual z value with the interpolated z value of the cloth.
           If the distance is within a threshold (epsilon_ground), the point is labeled
           as ground.
        :param csf_eg: CSF epsilon ground tolerance to classify points as ground
        :return: (list[bool]) a mask where True indicates that the point is ground
        """
        if self.grid is None:
            print("No particles found.")
            exit()

        ground_mask = []
        pt_height_from_ground = []

        # calculate bounds
        x_min, x_max = self.pts[:, 0].min(), self.pts[:, 0].max()
        y_min, y_max = self.pts[:, 1].min(), self.pts[:, 1].max()
        z_min, z_max = self.pts[:, 2].min(), self.pts[:, 2].max()

        width, depth = x_max - x_min, y_max - y_min

        # find xy center of grid
        x_center, y_center = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)

        # determine the grid size (cols, rows) based on resolution and point cloud bounds and add buffer.
        num_cols = int(width / self.res) + (2 * self.buffer)
        num_rows = int(depth / self.res) + (2 * self.buffer)

        # with the same formular as in place_particles using resolution, width, depth, center of the cloth,
        # we can find out in which cell (i,j) each point lays.
        # pos_x = x_center + (j - (num_cols - 1) / 2) * self.res
        # pos_y = y_center + (i - (num_rows - 1) / 2) * self.res

        # if we solve this formulas now for j and i, we get floating point values
        # like: 39.806749999988824 46.48149999999441, where 39, 46 is the index(i, j) of the top-left particle
        # of the cell and the decimal value is the normalized distance (0-1) to the neighbouring particles.
        # This is exactly what we need for bilinear interpolation.

        for pt in tqdm.tqdm(self.pts):
            pos_x, pos_y, pos_z = pt[0], pt[1], pt[2]
            # calc offset from center for current particle
            j_float = (pos_x - x_center) / self.res + (num_cols - 1) / 2
            i_float = (pos_y - y_center) / self.res + (num_rows - 1) / 2

            c = int(j_float)  # column index (j)
            r = int(i_float)  # row index (i)

            n1 = self.grid[r + 1][c]  # bottom-left particle of cell
            n2 = self.grid[r + 1][c + 1]  # bottom-right particle of cell
            n3 = self.grid[r][c + 1]  # top-right particle of cell
            n4 = self.grid[r][c]  # top-right particle of cell

            # slightly modified formula 5.10 (in the book) as we already have the
            # x and y distance from particle n4
            dx = j_float - c  # x distance from n4 to p
            dy = i_float - r  # y distance from n4 to p

            # now based on the formula described in the book (Bilinear Interpolation):
            q_z = dx / 1 * (n3.z - n4.z) + n4.z
            r_z = dx / 1 * (n2.z - n1.z) + n1.z
            p_z = (1 - dy) / 1 * (q_z - r_z) + r_z

            # calculate the distance between the z value of the point and the z value
            # of the cloth at the points xy-coords. If within threshold -> class ground
            dist = abs(p_z - pos_z)
            pt_height_from_ground.append(float(p_z - pos_z))  # (could be negative if point is slightly below cloth)

            # --csf_e CSF epsilon ground -> the threshold distance a point
            # can be away from a particle and still be classified as ground
            epsilon_ground = csf_eg  # default 0.5

            if dist < epsilon_ground:
                ground_mask.append(True)
            else:
                ground_mask.append(False)

        return ground_mask, pt_height_from_ground

    def create_dtm(self, las_header, mask):

        # count number of ground points (where mask = True)
        count = np.count_nonzero(mask)

        # update header point count and create new LasData object
        new_header = las_header.copy()
        new_header.point_count = count
        las = laspy.LasData(new_header)

        # write pts as xyz coords & apply mask
        las.x = self.pts[:, 0][mask]
        las.y = self.pts[:, 1][mask]
        las.z = -self.pts[:, 2][mask]  # invert z values to get upright orientation

        print("saved as dtm.tiff")
        las_to_tif(las, "dtm")

    def create_dsm(self, las_header, mask):
        # TODO: This is not working properly. It is using the tin.interpolate which
        # TODO: yields wrong results in areas of trees (ground points and tree points are both projected into 2d -> interpolation wrong values)

        # save point cloud as new LasData object
        las = laspy.LasData(las_header)

        # write pts as xyz coords
        las.x = self.pts[:, 0]
        las.y = self.pts[:, 1]
        las.z = -self.pts[:, 2]  # invert z values to get upright orientation

        print("saved as dsm.tiff")
        las_to_tif(las, "dsm")

    def viz_iter(self):
        # iterate through the points and draw one by one
        print("viz")
        pts = []
        is_movable = []
        z_prev = []
        closest_p = []
        if self.grid is None:
            print("No particles found.")
            exit()

        rows, cols = self.grid.shape
        for r in range(rows):
            for c in range(cols):
                p = self.grid[r, c]
                pts.append([p.x, p.y, p.z])
                current_pts = np.array(pts, dtype=np.float64)
                is_movable.append(p.is_movable)
                z_prev.append(p.z_prev)
                closest_p.append(p.closest_elevation_point)

                rr.log(
                    "cloth_particles_iterate",
                    rr.AnyValues(
                        is_movable=is_movable,
                        z_prev=z_prev,
                        #closest_z=closest_p,
                    ),
                    rr.Points3D(
                        current_pts,
                        radii=0.25,
                        colors=[150, 0, 0],
                    )
                )

    def viz_particle(self, id=0):
        if self.grid is None:
            print("No particles found.")
            return

        pts = []  # Map Points3D
        is_movable = []  # Map AnyValues
        z_prev = []  # Map AnyValues

        rows, cols = self.grid.shape
        for r in range(rows):
            for c in range(cols):
                p = self.grid[r, c]

                pts.append([p.x, p.y, p.z])  # Map Points3D
                is_movable.append(p.is_movable)  # Map AnyValues
                z_prev.append(p.z_prev)  # Map AnyValues
        pts = np.array(pts, dtype=np.float64)

        rr.set_time(timeline="step", sequence=id)
        rr.log(
            f"cloth_particles",
            rr.AnyValues(is_movable=is_movable, z_prev=z_prev, ),
            rr.Points3D(pts, radii=0.25, colors=[170, 0, 0], )
        )
