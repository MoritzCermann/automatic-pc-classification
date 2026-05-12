from collections import deque

import numpy as np
import scipy.spatial
import laspy

import rerun as rr
from pyntcloud.samplers import points
from scipy import spatial

from utils import *
import tqdm

def eigenvalue_region_growing(coords, tree, returns, k=96, threshold = 1, min_size=2000):
    """
    Finds points likely belonging to class "vegetation" using region growing
    :param coords: numpy array of X, Y, Z coordinates for each point
    :param tree: KDTree for point coordinates
    :param returns: numpy array of number-of-returns for each point
    :param k: neighbourhood size for kNN
    :param threshold: minimum lowest eigenvalue for a point to be considered
    :param min_size: minimum size of the region to be considered a tree
    :return class_mask: mask of points classified as vegetation
    """
    # nr of points
    n = coords.shape[0]
    eigenvalues = np.zeros((n, 3))
    all_neighbours = []
    visited = np.zeros(n)

    # array of just smallest eigenvalues
    es = np.zeros(n)

    for i in tqdm.tqdm(range(n)):
        # find indices of neighbours
        idx = tree.query(coords[i], k)[1]

        # build covariance matrix of neighbour coordinates
        neighbours = coords[idx]
        cov = np.cov(neighbours.transpose())

        #sort eigenvalues
        e = -np.sort(-np.abs((np.linalg.eigvals(cov))))
        # "normalise" the eigenvalues
        e = e / np.linalg.norm(e)

        # store the eigenvalues and smallest eigenvalue
        # the neighbors are stored as an optimization, so we don't need to reiterate through the KDTree again
        eigenvalues[i] = e
        all_neighbours.append(idx)

    # extract smallest eigenvalue
    e = eigenvalues[:,2]
    # initial seeds: points with highest smallest eigenvalue
    initial_seeds = -np.argsort(-e)
    current_region_id = 1

    for i in tqdm.tqdm(range(n)):
        # find starting point
        index = initial_seeds[i]
        # find if point has been visited and meets the conditions:
        if visited[index] == 0 and e[index]*returns[index] > 0.8:
            queue = deque([index])
            visited[index] = current_region_id
            while len(queue) != 0:
                element = queue.popleft()
                neighbours = all_neighbours[element]
                for neighbour in neighbours:
                    if visited[neighbour] == 0 and e[neighbour] > threshold:
                        visited[neighbour] = current_region_id
                        queue.append(neighbour)
            current_region_id += 1

    # count points per region
    unique, counts = np.unique(visited, return_counts=True)
    d = dict(zip(unique, counts))
    trees = []

    # class as trees only if the region is above a certain size
    for key in d.keys():
        if key == 0:
            continue
        if d[key] > min_size:
            trees.append(key)
        else:
            continue

    tree_arr = np.array(trees)
    tree_mask = np.full((n,), False)
    for i in tqdm.tqdm(range(n)):
        if np.isin(visited[i], tree_arr):
            tree_mask[i] = True

    return tree_mask


def main():
    # with laspy.open("../local/AHN5_C_192000_309000.laz") as lasfile:
    #     las = lasfile.read()
    #     cropped = crop(las)
    #     out = eigenvalue_region_growing(cropped, 96, 0.1, 2000)
    #     out.write("../local/AHN_rg_96_2000_classed.laz")
    #     print("saved")
    pass


if __name__ == "__main__":
    main()