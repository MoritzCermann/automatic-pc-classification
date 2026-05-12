import numpy as np
import rerun as rr
import rasterio

from utils import *
import csf
from ransac import *
from region_growing import *
from eigenvalue_classify import *


class ClassificationWorkflow:
    """
    ClassificationWorkflow implements the full classification workflow and
    handles the algorithm settings.
    """

    def __init__(self,
                 # Arguments for CSF
                 csf_r=1.5,
                 csf_iter=500,
                 csf_ezmax=0.05,
                 csf_g=0.7,
                 csf_t=0.7,
                 csf_eg=0.45,
                 # Region growing parameters
                 rg_k=40,
                 rg_similarity_threshold=0.98,
                 rg_curvature_threshold=0.008,
                 rg_height=2,
                 # Buildings general parameters
                 bdg_use_n_returns_threshold=False,
                 bdg_n_returns_threshold=2,
                 # Vegetation general parameters
                 vg_use_height_threshold=True,
                 vg_height_threshold=2,
                 vg_prioritize=True,
                 # Eigenvalue region growing parameters
                 eig_rg_k=96,
                 eig_rg_threshold=0.1,
                 eig_rg_min_size=2000,
                 # Tuning of building hyperparameters
                 tune_building_mode=False):
        """
        Initializes the settings for the classification.

        :param csf_r: CSF grid resolution
        :param csf_iter: CSF maximum iterations
        :param csf_ezmax: CSF tolerance espilon_zmax to stop the iterations if the displacement of all particles is less than e_zmax
        :param csf_g: CSF gravity
        :param csf_t: CSF tension
        :param csf_eg: CSF epsilon ground tolerance to classify points as ground

        :param rg_k: kNN neighborhood size for the region growing algorithm.
        :param rg_similarity_threshold: The similarity threshold used for the region growing algorithm.
        :param rg_curvature_threshold: The curvature threshold used for the region growing algorithm.
        :param rg_height: The minimum height to consider a point for region growing algorithm

        :param bdg_use_n_returns_threshold: Whether or not to use a number of returns threshold for buildings.
        :param bdg_n_returns_threshold: Minimum number of returns for buildings.

        :param vg_use_height_threshold: Whether or not to use a height threshold for vegetation.
        :param vg_height_threshold: The vegetation height threshold. Only points >= this threshold
            will be considered as part of vegetation.
        :param vg_prioritize: If vegetation should be prioritized over buildings if a point is classified as both.

        :param eig_rg_k: For eigenvalue region growing: kNN neighborhood size to extract eigenvalues.
        :param eig_rg_threshold: The similarity threshold used for the region growing algorithm.
        :param eig_rg_min_size: For eigenvalue region growing: neighbourhood radius.
        """
        # Arguments for CSF
        self.csf_r = csf_r
        self.csf_iter = csf_iter
        self.csf_ezmax = csf_ezmax
        self.csf_g = csf_g
        self.csf_t = csf_t
        self.csf_eg = csf_eg

        # Region growing parameters
        self.rg_k = rg_k
        self.rg_similarity_threshold = rg_similarity_threshold
        self.rg_curvature_threshold = rg_curvature_threshold
        self.rg_height = rg_height

        # General building parameters
        self.bdg_use_n_returns_threshold = bdg_use_n_returns_threshold
        self.bdg_n_returns_threshold = bdg_n_returns_threshold

        # General vegetation parameters
        self.vg_use_height_threshold = vg_use_height_threshold
        self.vg_height_threshold = vg_height_threshold
        self.vg_prioritize = vg_prioritize

        # Eigenvalue region growing parameters
        self.eig_rg_k = eig_rg_k
        self.eig_rg_threshold = eig_rg_threshold
        self.eig_rg_min_size = eig_rg_min_size

        # Tuning mode for buildings only outputs the building mask (excluding the ground)
        self.tune_building_mode = tune_building_mode

    def set_region_growing_parameters(self, rg_k, rg_similarity_threshold, rg_curvature_threshold):
        # This function is only used for tuning the parameters
        self.rg_k = rg_k
        self.rg_similarity_threshold = rg_similarity_threshold
        self.rg_curvature_threshold = rg_curvature_threshold

    def read_point_cloud(self, las):
        # read point cloud and store the points
        self.x = np.array(las.x, dtype=np.float64)
        self.y = np.array(las.y, dtype=np.float64)
        self.z = np.array(las.z, dtype=np.float64)
        self.pts = np.vstack((self.x, self.y, self.z)).T
        self.n_pts = self.pts.shape[0]

        # store number of returns
        self.n_returns = np.array(las.number_of_returns, dtype=np.uint16)

        # turn point cloud upside down (invert)
        self.pts_inv = np.vstack((self.x, self.y, -self.z)).transpose()  # does this also work okay if points are far from 0?

        # create a KD tree
        self.kd_tree = spatial.KDTree(self.pts)

    def classify_all(self, las, viz):
        """
        This serves as the main function that is called form hw03. It ultimately
        executes all algorithms & functions & processing steps in a single place.

        It takes the point cloud as well as some arguments as input and returns
        a list of class id's with length(point cloud) -> [1, 1, 1, 5, 6, ...]
        :param las: to point cloud as LasData object
        :param viz: Use rerun to visualize the process and results
        :return: list of class id's -> [1, 1, 1, 5, 6, ...]
        """

        # 0. Read points from point cloud
        self.read_point_cloud(las)
        print("reading completed")

        # 1. Classify ground points using the Cloth Simulation Filter. We also get the height above
        # ground (DTM) for all points
        mask_ground, pt_height = self.classify_ground(las.header, viz.ground)
        print("ground classified")

        # 2. Classify the buildings
        mask_buildings = self.classify_buildings(mask_ground, pt_height, viz)
        print("buildings classified")
        
        # If tuning buildings is enabled, skip vegetation
        if self.tune_building_mode:
            return self.integrate_tune_building_mode(mask_ground, mask_buildings)

        # 3. Classify the vegetation
        mask_trees = self.classify_trees(pt_height)
        print("vegetation classified")

        # 4. Get a seamless classification of all points
        return self.integrate_all_classes(mask_ground, mask_buildings, mask_trees)
    
    def integrate_tune_building_mode(self, mask_ground, mask_buildings):
        # Initialize as "unassigned" (1)
        classes = np.ones((self.n_pts,), np.uint16)

        # Classify ground as ground (2)
        classes = np.where(mask_ground, 2, classes)

        # Points classified as building and not ground, are assigned building (6)
        classes = np.where(mask_buildings & ~mask_ground, 6, classes)

        return classes

    def integrate_all_classes(self, mask_ground, mask_buildings, mask_trees):
        """
        Integrates the masks of all sub-algorithms to create the final classification of the points.

        :param mask_ground: The ground mask (true iff point is detected as ground)
        :param mask_buildings: The building mask (true iff point is detected as building)
        :param mask_trees: The vegetation mask (true iff point is detected as vegetation)
        :return: Array of the assigned class (1: unassigned, 2: ground, 5: high vegetation, 6: building) per point
        """

        # Initialize as "unassigned" (1)
        classes = np.ones((self.n_pts,), np.uint16)

        # Classify ground as ground (2)
        classes = np.where(mask_ground, 2, classes)

        # Remove (possibly remaining) ground points from building and tree masks
        mask_buildings &= ~mask_ground
        mask_trees &= ~mask_ground

        # Points only classified as building, are assigned building (6)
        classes = np.where(mask_buildings & ~mask_trees, 6, classes)

        if self.vg_prioritize:
            # Points classified as vegetation, are always assigned high vegetation (5)
            # This includes points that were assigned both tree and building (that are not ground)
            classes = np.where(mask_trees, 5, classes)
        else:
            # Points only classified as vegetation, are assigned high vegetation (5)
            # Points that were assigned both tree and building (that are not ground)
            # remain as unassigned (1)
            classes = np.where(mask_trees & ~mask_buildings, 5, classes)

        return classes


    def classify_ground(self, las_header, viz):
        """
        Classifies the points as ground / non-ground, using the Cloth Simulation Filter.

        :param las_header: contains information about crs, transform, nodata...
        :param viz: the visualization settings.
        :return: mask: a boolean mask representing ground(True) or non ground(False)
                pt_height: a List of height values above the ground (can also be negative values)
        """

        if viz:
            rr.init("myview", spawn=True)
            rr.log("raw_point_cloud", rr.Points3D(self.pts_inv, colors=[90, 90, 90], radii=0.1,),)

        # --csf_r CSF grid resolution
        resolution = self.csf_r  # default 2.0

        # --csf_tension CSF tension scale factor
        # higher value(~0.8): stiff cloth (good for flat terrain),
        # low value(~0.5): drapes more (better for uneven terrain)
        tension = self.csf_t  # default 0.8

        # extend the cloth grid beyond the point cloud's bounding box
        cloth_buffer = 1  # (internal parameter)

        # vertical offset used to place the particles above the highest
        # point of the point cloud
        z_offset = 0.05  # (internal parameter)

        # INITIALIZE CLOTH AND PLACE PARTICLES
        cloth = csf.Cloth(self.pts_inv, resolution, tension, cloth_buffer, z_offset)
        cloth.place_particles()

        # SIMULATE
        cloth.simulate_physics(self.csf_g, self.csf_iter, self.csf_ezmax, viz)

        # CLASSIFY
        mask, pt_height = cloth.classify(self.csf_eg)
        mask = np.asarray(mask, dtype=bool)

        # CREATE DTM & DSM
        # Skip this step if tune buildings mode is enabled
        if not self.tune_building_mode:
            cloth.create_dtm(las_header, mask)
        # cloth.create_dsm(las_header, mask)

        # VIZ
        if viz:
            # GROUND POINTS
            col_classify = np.where(
                mask[:, None],
                np.array([255, 255, 0]),  # True  -> yellow
                np.array([150, 150, 150])  # False -> grey
            )
            rr.log("ground_noground", rr.AnyValues(mask=mask),
                rr.Points3D(self.pts_inv, radii=0.3, colors=col_classify,))

            # DTM
            with rasterio.open("dtm.tiff") as img:
                dtm_data = img.read(1)
                rr.log("dtm", rr.DepthImage(dtm_data, meter=1.0))

            # ABOVE 2M (for inverted pc)
            h_threshold = 2
            np_pt_height = np.array(pt_height)
            mask_above_threshold = np_pt_height > h_threshold
            above2m_pts = self.pts_inv[mask_above_threshold]
            rr.log("above_2m", rr.Points3D(above2m_pts, colors=[0, 32, 255], radii=0.3, ), )

            # BELOW 2M & NOT GROUND (for inverted pc)
            mask_below_2m = np_pt_height < h_threshold
            mask_below_threshold = mask_below_2m & (~np.array(mask))
            below2m_pts = self.pts_inv[mask_below_threshold]
            rr.log("below_2m", rr.Points3D(below2m_pts, colors=[255, 96, 208], radii=0.3, ), )

            # MAX MIN POINT
            min_val = min(pt_height)
            max_val = max(pt_height)
            min_idx = pt_height.index(min_val)
            max_idx = pt_height.index(max_val)
            min_point = self.pts_inv[min_idx]
            max_point = self.pts_inv[max_idx]
            minmax_points = np.vstack([min_point, max_point])
            print(f"Min Value: {min_val} - Index: {min_idx}")
            print(f"Max Value: {max_val} - Index: {max_idx}")
            rr.log("minmax", rr.Points3D(minmax_points, colors=[0, 255, 0], radii=1, ), )

        return mask, pt_height

    def classify_buildings(self, mask_ground, pt_height, viz: VisualizationSettings):
        """
        Classifies the points as building / non-building, using a region growing algorithm
        that involves normals and curvature. Additionally, a height threshold and a
        number of returns threshold may be applied.
        
        :param mask_ground: a boolean mask representing ground(True) or non ground(False)
        :param pt_height: a List of height values above the ground (can also be negative values)
        :param viz: the visualization settings.
        :return veg_mask: a boolean mask representing building (True) or non-building (False)
        """

        # Initialize visualization
        if viz.buildings_final:
            rr.init("buildings_view", spawn=True)
            rr.log("raw_point_cloud", rr.Points3D(self.pts, colors=[90, 90, 90], radii=0.1,),)

        # Classify the points as (non) building using a region growing algorithm
        building_mask = classify_region_growing(self.pts, self.rg_k, self.rg_similarity_threshold, self.rg_curvature_threshold, self.rg_height, mask_ground, pt_height)

        # Consider number of returns for buildings
        if self.bdg_use_n_returns_threshold:
            print(f"Applying a number of returns threshold to buildings (<= {self.bdg_n_returns_threshold})")

            # Only consider points <= this number of returns as buildings
            mask_above_n_returns = self.n_returns <= self.bdg_n_returns_threshold
            building_mask &= mask_above_n_returns
            
        # VIZ
        if viz.buildings_final:
            col_classify = np.where(
                building_mask[:, None],
                np.array([255, 255, 0]),  # True  -> yellow
                np.array([150, 150, 150])  # False -> grey
            )
            rr.log("building_nobuilding", rr.AnyValues(mask=building_mask),
                rr.Points3D(self.pts, radii=0.3, colors=col_classify,))
            
        # Return the mask
        return building_mask

    def classify_trees(self, pt_height):
        """
        Classifies the points as (high) vegetation / non-(high) vegetation, using a region growing algorithm
        that involves eigenvalues. Additionally, a height threshold may be applied.
        
        :param pt_height: a List of height values above the ground (can also be negative values)
        :return veg_mask: a boolean mask representing (high) vegetation (True) or non-(high) vegetation (False)
        """

        # Run eigenvalue region growing algorithm
        veg_mask = eigenvalue_region_growing(self.pts, self.kd_tree, self.n_returns, self.eig_rg_k,
                                             self.eig_rg_threshold, self.eig_rg_min_size)

        # Consider height threshold for vegetation
        if self.vg_use_height_threshold:
            print(f"Applying a height threshold to vegetation (>= {self.vg_height_threshold})")

            # Height threshold used to find all points above X meters from ground
            mask_above_threshold = np.array(pt_height) >= self.vg_height_threshold

            # Only consider points >= this height as (high) vegetation
            veg_mask &= mask_above_threshold
        
        return veg_mask
