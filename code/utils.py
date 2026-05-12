import numpy as np
import rasterio
import startinpy
from scipy import spatial

classes = {
    0: "never_classified",
    1: "unassigned",
    2: "ground",
    3: "low_vegetation",
    4: "medium_vegetation",
    5: "high_vegetation",
    6: "building",
    7: "low_point_noise",
    # 8 reserved
    9: "water",
    10: "rail",
    11: "road_surface"
}

class VisualizationSettings:
    """
    Settings for visualizing subsequent steps.
    """
    def __init__(self, ground=False, buildings_final=False, trees=False):
        self.ground = ground
        self.buildings_final = buildings_final
        self.trees = trees

def get_neighborhoods(pts, max_k):
    """
    Get the k nearest neighbors of all points, using the maximum k needed throughout the full workflow.
    This can be used as a shared function before the individual algorithms use the neighborhood information,
    in order to save time.
    
    :param pts: The points (x,y,z)
    :param max_k: The maximum k needed throughout the full workflow.
    :return: The KD tree, the neighbor indexes per point, and the neighbor distances.
    """

    print("Determining kNN with k=", max_k)
    
    kd_tree = spatial.KDTree(pts)

    neighbor_idxs = np.zeros((pts.shape[0],max_k), dtype=np.uint64)
    neighbor_dists = np.zeros((pts.shape[0],max_k), dtype=np.float32)

    for idx, pt in enumerate(pts):
        dists, idxs = kd_tree.query(pt, max_k)

        neighbor_dists[idx] = dists
        neighbor_idxs[idx] = idxs

    print("Finished kNN")

    return kd_tree, neighbor_idxs, neighbor_dists

class Tin:
    def __init__(self) -> None:
        self.dt = startinpy.DT()

    def insert_points(self, pts) -> None:
        # per Hugo's advice in the lecture, mass insert with a bbox
        self.dt.insert(pts, insertionstrategy="BBox")

    def interpolate(self, pt):
        # laplacian interpolation to get heights at centres of pixel
        # returns np.nan if outside convex hull
        return self.dt.interpolate({'method': 'Laplace'}, pt, strict=False)

def las_to_tif(las, name):
    """
    creates a GeoTIFF file from laspy object
    :param las: laspy object
    :return: none
    """
    print("Creating raster file from point cloud (dtm/dsm) ...")
    # initialise tin
    tin = Tin()
    # insert all xyz coordinates of points into tin
    tin.insert_points(las.xyz)
    # print('tin constructed')
    xmin, xmax, ymin, ymax = bounds(las)
    # to construct the numpy array, I'm using the x and y dimensions of the point cloud
    # I'm rounding (rather than flooring) mainly to account for floating point errors (499.999...)
    xdim = int(round(xmax - xmin))
    ydim = int(round(ymax - ymin))
    # affine transformation matrix
    # following example at rasterio.rtfd.io/en/latest/quickstart.html#opening-a-dataset-in-writing-mode
    transform = rasterio.transform.Affine.translation(xmin, ymax) * rasterio.transform.Affine.scale(1, -1)
    # initialise an np array
    # once again, i indexes rows, j indexes columns, and dims are rows (y) x columns (x)
    n2 = np.zeros((ydim, xdim))
    for i in range(n2.shape[0]):
        for j in range(n2.shape[1]):
            # interpolate at centre of each cell
            value = tin.interpolate([[xmin + 0.5 + j, ymax - 0.5 - i]])[0]
            if np.isnan(value):
                # if outside of convex hull, write nodata
                n2[i, j] = -9999
            else:
                n2[i, j] = value

    try:
        crs = rasterio.CRS.from_epsg(las.header.parse_crs().to_epsg())
    except Exception as e:
        print(f'No crs found: {e}')
        crs = rasterio.CRS.from_epsg(28992)

    # save as dtm.tiff
    with rasterio.open(
            f'./data/{name}.tiff',
            "w",
            driver="GTiff",
            height=n2.shape[0],
            width=n2.shape[1],
            count=1,
            dtype=np.float32,
            crs=crs,
            transform=transform,
            nodata=-9999
    ) as out:
        out.write(n2, 1)


def bounds(las):
    """
    extracts bounds of a laspy object from its header
    :param las: laspy object
    :return: 4-tuple of xmin, xmax, ymin, ymax
    """
    header = las.header
    x_centre = (header.x_min + header.x_max) / 2
    y_centre = (header.y_min + header.y_max) / 2

    if abs(header.x_max - header.x_min) < 500:
        # keep original xmin, xmax if pt cloud is smaller than 500m in x direction
        xmin = header.x_min
        xmax = header.x_max
    else:
        # calculate new xmin, xmax as centre ± 250m if bigger
        xmin = x_centre - 250
        xmax = x_centre + 250

    if abs(header.y_max - header.y_min) < 500:
        # keep original xmin, xmax if pt cloud is smaller than 500m in x direction
        ymin = header.y_min
        ymax = header.y_max
    else:
        # calculate new xmin, xmax as centre ± 250m if bigger
        ymin = y_centre - 250
        ymax = y_centre + 250

    return xmin, xmax, ymin, ymax

def crop(las):
    """
    crops the point cloud to 500x500
    :param las: laspy object
    :return: cropped laspy object
    """
    xmin, xmax, ymin, ymax = bounds(las)
    x, y = las.x, las.y
    # create a mask from bounds
    mask = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    # crop according to mask
    cropped_las = las[mask]  # slicing prevents the loss of (small) x,y,z, while las.points[mask].copy() somehow leads to issues
    return cropped_las