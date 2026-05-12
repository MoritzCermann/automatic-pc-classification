"""
    NOTE: This RANSAC implementation is a previous attempt at detecting buildings.
    It is not integrated into the final workflow and only left as reference (as it is briefly discussed in the report).
"""

import random as r
import numpy as np
import rerun as rr
from time import time

from utils import *

def gridded_ransac(pts, dist_eps, min_plane_size, iter_single_plane, cell_size):
    # Create grid with the cell resolution
    cells = create_cells(pts, cell_size)

    # Initialize building mask with False
    building_mask = np.full((pts.shape[0], ), False)

    # Per cell, try to find a plane
    for idx, cell_idxs in enumerate(cells):
        simple_ransac(pts[cell_idxs], building_mask, cell_idxs, dist_eps, min_plane_size, iter_single_plane)

        if idx % 100 == 0:
            print(f"Finished processing cell {idx}")

    return building_mask

def create_cells(pts, cell_size):
    t_0 = time()
    print("Start finding cells")

    # Calculate bounds of point cloud
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()

    # TODO: could try to speed up operations by sorting first
    # sorted_pts = np.sort(pts, axis=0)
    
    # Iterate through cells
    cells = []
    x_curr_min = x_min
    while x_curr_min <= x_max:
        y_curr_min = y_min
        while y_curr_min <= y_max:
            # Find points in the cell
            cell_pts_idxs = np.where((pts[:, 0] >= x_curr_min) & (pts[:, 0] < x_curr_min + cell_size) & \
                                     (pts[:, 1] >= y_curr_min) & (pts[:, 1] < y_curr_min + cell_size))[0]

            # Append cell
            if cell_pts_idxs.shape[0] > 0:
                cells.append(cell_pts_idxs)

            y_curr_min += cell_size
        x_curr_min += cell_size

    t_1 = time()
    print(f"Finding cells took {t_1-t_0}s, there are {len(cells)} cells")

    return cells

def simple_ransac(pts, building_mask, pts_idxs, dist_eps, min_plane_size, iter_single_plane):
    """
    Implements a simple version for plane detection using RANSAC.
    
    :param pts: The non-ground points (x,y,z)
    :param pts_idxs: The indices of the non-ground points
    :param dist_eps: The distance epsilon for a point to be considered part of a plane.
    :param min_plane_size: The minimum amount of points in a plane.
    :param iter_single_plane: The number of iterations k for a single RANSAC iteration.
    :param cell_size: The cell size (width and height) for the gridded neighborhood.
    """
    
    # If there are not enough points, no plane can be found, so return
    if pts.shape[0] < min_plane_size:
        return

    # Try to find a plane
    plane_mask, plane_pts, plane_pts_idxs, n_pts_plane, _ = find_plane(pts, iter_single_plane, dist_eps)

    # If plane is not defined, return
    if plane_mask is None:
        return

    # If number of points in plane < min plane size, return
    if n_pts_plane < min_plane_size:
        return

    # Add the points to be considered buildings
    # Get idxs in initial point array by using pts_idxs
    plane_pts_idxs_initial = pts_idxs[plane_pts_idxs]
    building_mask[plane_pts_idxs_initial] = True

def find_plane(pts, iter_single_plane, dist_eps):
    """
    Find a plane for the given points, using the RANSAC algorithm.
    
    :param pts: The points (x,y,z)
    :param dist_eps: The distance epsilon for a point to be considered part of a plane.
    :param iter_single_plane: The number of iterations k for a single RANSAC iteration.
    """

    # TODO: height threshold, number of returns threshold

    n_pts = pts.shape[0]

    # Store best state
    best_n_pts_plane = 0
    best_plane_mask = None
    best_defining_pts = None
    best_plane_pts = None
    best_plane_pts_idxs = None

    for _ in range(iter_single_plane):
        # Choose 3 random points to define the plane
        # TODO: what if points are collinear?
        random_idxs = np.random.choice(n_pts, 3, replace=False)
        selected_pts = pts[random_idxs, :]

        # Reference for distance calculation:
        # https://stackoverflow.com/questions/55189333/how-to-get-distance-from-point-to-plane-in-3d

        # Calculate plane normal
        plane_n = np.cross(selected_pts[1] - selected_pts[0], selected_pts[2] - selected_pts[0])
        plane_n /= np.linalg.norm(plane_n)

        # Calculate distances of all points to the plane
        dists = np.abs((pts - selected_pts[0]) @ plane_n)

        # Check which points are in the plane
        pts_plane_mask = dists < dist_eps

        # Get point indices and number of points
        plane_pts_idxs = np.where(pts_plane_mask)[0]
        n_pts_plane = plane_pts_idxs.shape[0]

        # If needed, update best score and plane
        # NOTE: Here, the points that are part of the plane's definition are included in the count 
        #  (so it will always be >= 3). This differs from the book's pseudocode.
        if n_pts_plane > best_n_pts_plane:
            best_n_pts_plane = n_pts_plane
            best_plane_pts = pts[plane_pts_idxs]
            best_plane_pts_idxs = plane_pts_idxs
            best_plane_mask = pts_plane_mask
            best_defining_pts = random_idxs

    return best_plane_mask, best_plane_pts, best_plane_pts_idxs, best_n_pts_plane, best_defining_pts
