from collections import deque

import laspy
import tqdm

from utils import *
from scipy import spatial
import numpy as np

def classify_region_growing(las, k, similarity_threshold, curvature_threshold, minimum_height, mask, pt_height):
    print("k: {0}, similarity: {1}, curvature: {2}".format(k, similarity_threshold, curvature_threshold))
    coords = las
    tree = spatial.KDTree(coords)
    n = coords.shape[0]

    all_neighbors = []
    eigenvalues = np.zeros((n, 3))
    normals = np.zeros((n, 3))
    curvatures = np.zeros(n)
    visited = np.zeros(n)

    for i in tqdm.tqdm(range(n)):
        idx = tree.query(coords[i], k)[1]
        neighbours = coords[idx]

        cov = np.cov(neighbours.transpose())

        eigen_values, eigen_vectors = np.linalg.eigh(cov)

        normal = eigen_vectors[:, 0]
        curvature = 0
        if eigen_values[0] + eigen_values[1] + eigen_values[2] != 0:
            curvature = eigen_values[0] / (eigen_values[0] + eigen_values[1] + eigen_values[2])

        # store the eigenvalues, normal, curvature and neighbors for each point
        # the neighbors are stored as an optimization, so we don't need to reiterate through the KDTree again
        eigenvalues[i] = eigen_values
        normals[i] = normal
        curvatures[i] = curvature
        all_neighbors.append(idx)

    initial_seeds = np.argsort(curvatures)
    current_region_id = 1

    for i in tqdm.tqdm(range(n)):
        index = initial_seeds[i]
        if pt_height[index] < minimum_height:
            visited[index] = -1
        if mask[index]:
            visited[index] = -1

    for i in tqdm.tqdm(range(n)):
        index = initial_seeds[i]
        if visited[index] == 0 and curvatures[index] < curvature_threshold:
            queue = deque([index])
            visited[index] = current_region_id
            while len(queue) != 0:
                element = queue.popleft()
                neighbours = all_neighbors[element]
                for neighbour in neighbours:
                    if visited[neighbour] == 0:
                        similarity = np.abs(np.dot(normals[element], normals[neighbour]))
                        if similarity > similarity_threshold:
                            visited[neighbour] = current_region_id
                            if curvatures[neighbour] < curvature_threshold:
                                queue.append(neighbour)

    return visited > 0

def main():
    with laspy.open("../local/AHN5_C_192000_309000.laz") as lasfile:
        las = lasfile.read()
        cropped = crop(las)

        # out_region_256098005 = classify_region_growing(cropped, 256, 0.98, 0.05)
        # out_region_256098005.write("../local/out_region_256098005.laz")
        # print("saved to out_region_256098005.laz")

        # out_region_20 = classify_region_growing(cropped, 20, 0.98, 0.05)
        # out_region_20.write("../local/out_region_20.laz")
        # print("saved to out_region_20.laz")

        # out_region_25 = classify_region_growing(cropped, 25, 0.98, 0.05)
        # out_region_25.write("../local/out_region_25.laz")
        # print("saved to out_region_25.laz")

        # out_region_30 = classify_region_growing(cropped, 30, 0.98, 0.05)
        # out_region_30.write("../local/out_region_30.laz")
        # print("saved to out_region_30.laz")
        #
        # out_region_35 = classify_region_growing(cropped, 35, 0.98, 0.05)
        # out_region_35.write("../local/out_region_35.laz")
        # print("saved to out_region_35.laz")
        #
        # out_region_40 = classify_region_growing(cropped, 40, 0.98, 0.05)
        # out_region_40.write("../local/out_region_40.laz")
        # print("saved to out_region_40.laz")
        #
        # out_region_15 = classify_region_growing(cropped, 15, 0.98, 0.05)
        # out_region_15.write("../local/out_region_15.laz")
        # print("saved to out_region_15.laz")
        #
        # out_region_10 = classify_region_growing(cropped, 10, 0.98, 0.05)
        # out_region_10.write("../local/out_region_10.laz")
        # print("saved to out_region_10.laz")

        # out_region_128 = classify_region_growing(cropped, 128)
        # out_region_128.write("../local/out_region_128.laz")
        # print("saved to out_region_128.laz")
        #
        # out_region_50 = classify_region_growing(cropped, 50)
        # out_region_50.write("../local/out_region_50.laz")
        # print("saved to out_region_50.laz")
        #
        # out_region_20 = classify_region_growing(cropped, 20)
        # out_region_20.write("../local/out_region_20.laz")
        # print("saved to out_region_20.laz")
        #
        # out_region_10 = classify_region_growing(cropped, 10)
        # out_region_10.write("../local/out_region_10.laz")
        # print("saved to out_region_10.laz")
        #
        # out_region_2 = classify_region_growing(cropped, 2)
        # out_region_2.write("../local/out_region_2.laz")
        # print("saved to out_region_2.laz")

        out_region_25098001 = classify_region_growing(cropped, 25, 0.98, 0.01)
        out_region_25098001.write("../local/out_region_25098001.laz")
        print("saved to out_region_25098001.laz")

        out_region_25098002 = classify_region_growing(cropped, 25, 0.98, 0.02)
        out_region_25098002.write("../local/out_region_25098002.laz")
        print("saved to out_region_25098002.laz")

        out_region_25098003 = classify_region_growing(cropped, 25, 0.98, 0.03)
        out_region_25098003.write("../local/out_region_25098003.laz")
        print("saved to out_region_25098003.laz")

        out_region_25096005 = classify_region_growing(cropped, 25, 0.96, 0.05)
        out_region_25096005.write("../local/out_region_25096005.laz")
        print("saved to out_region_25096005.laz")

        out_region_25097005 = classify_region_growing(cropped, 25, 0.97, 0.05)
        out_region_25097005.write("../local/out_region_25097005.laz")
        print("saved to out_region_25097005.laz")

        out_region_250985005 = classify_region_growing(cropped, 25, 0.985, 0.05)
        out_region_250985005.write("../local/out_region_250985005.laz")
        print("saved to out_region_250985005.laz")

        out_region_25099005 = classify_region_growing(cropped, 25, 0.99, 0.05)
        out_region_25099005.write("../local/out_region_25099005.laz")
        print("saved to out_region_25099005.laz")


if __name__ == "__main__":
    main()