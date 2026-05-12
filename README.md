# GEO1015 Assignment 3 - Automatic Classification of a Point Cloud

Note: This is a copy of the original project without any private student information.
The report can be found here: [Report.pdf](https://drive.google.com/file/d/1GRu4MAfg1J8dalp3WWHTYeDv-Js7aegp/view?usp=drive_link)

https://drive.google.com/file/d/1GRu4MAfg1J8dalp3WWHTYeDv-Js7aegp/view?usp=drive_link
## Members of Group 4
- Artemi Kurski
- Moritz Cermann
- Fanni Fiedrich
- Darius Floroiu

## Instructions for running the code

The code should be run from within the `GEO1015-assignment-3` folder, and not a subfolder (otherwise, the relative path references within the code will not work).

The command used to run the code is the following:
``python code/geo1015_hw03.py [[PATH TO LAZ FILE]] [[FLAGS]]``

To provide a concrete example:
``python code/geo1015_hw03.py local/AHN5_C_192000_309000.laz --csf_r 1.5 --csf_t 0.7--csf_iter 500 --viz ground --v_uh True``

### Expected input format

The code expects a LAZ or LAS file as input that has points with `x`, `y` and `z` coordinates, as well as the number of returns.

### Prerequisite external libraries

The code expects the following libraries to be installed:
- `scipy`
- `numpy`
- `laspy`
- `startinpy`
- `tqdm`
- `rasterio`
- `rerun-sdk`


## User-adjustable parameters
All arguments are exposed to the user. We recommend not to change the tolerance for the CSF algorithm.
### CSF

| **Argument**                   | **Flag**      | Type  | Default | Advised Range  | Description                                                                           |
| ------------------------------ | ------------- | ----- | ------- | -------------- | ------------------------------------------------------------------------------------- |
| Grid Resolution                | ``--csf_r``   | float | 1.5     | 1-2            | Resolution of the particle grid.                                                      |
| Max. Iterations                | `--csf_iter`  | int   | 500     | 300-700        | The maximum iterations.                                                               |
| Tolerance                      | `--csf_ezmax` | float | 0.05    | $\approx$ 0.05 | Stop the iterations if the displacement of all particles is less than this tolerance. |
| Gravity                        | `--csf_g`     | float | 0.7     | 0.5-0.7        | The downward displacement step size per iteration.                                    |
| Tension                        | `--csf_t`     | float | 0.7     | 0.3-0.9        | Rigidity of the cloth (lower means cloth drapes more flexibly).                       |
| $\varepsilon$ Ground Tolerance | `--csf_eg`    | float | 0.45    | 0.3-0.5        | Vertical tolerance for classifying a point as ground.                                 |

### General Vegetation Parameters
| **Argument**           | **Flag**   | Type  | Default | Advised Range | Description                                                                                |
| ---------------------- | ---------- | ----- | ------- | ------------- | ------------------------------------------------------------------------------------------ |
| Use Height Threshold   | ``--v_uh`` | bool  | True    | True or False | Whether the height threshold for vegetation should be used.                                |
| Height Threshold Value | `--v_vh`   | float | 2       | 0-3           | Only consider objects ≥ to a specific height (useful to, e.g., exclude bushes).            |
| Prioritize Vegetation  | `--v_pr`   | bool  | True    | True or False | If a point classified as both building and vegetation, should be classified as vegetation. |
### Eigenvalue Region Growing (Vegetation)
| **Argument**         | **Flag**       | Type  | Default | Advised Range | Description                                             |
| -------------------- | -------------- | ----- | ------- | ------------- | ------------------------------------------------------- |
| Number of Neighbours | ``--eig_rg_k`` | int   | 96      | 64 - 256      | Resolution of the particle grid.                        |
| Threshold            | `--eig_rg_t`   | float | 0.1     | 0.05 - 0.2    | Min. $\lambda_l$ of a point to be considered a tree.    |
| Minimum Size         | `--eig_rg_ms`  | int   | 2000    | 500 - 3000    | Min. point count of the region to be considered a tree. |
### General Building Parameters
| **Argument**            | **Flag**    | Type  | Default | Advised Range | Description                                                               |
| ----------------------- | ----------- | ----- | ------- | ------------- | ------------------------------------------------------------------------- |
| Use Number of Returns   | ``--b_unr`` | bool  | False   | True or False | Whether the the number of returns threshold for buildings should be used. |
| Number of Returns Value | `--b_nr`    | float | 2       | 0 - 2         | Only consider objects with a ≤ number of returns.                         |
### Region Growing (Buildings)
| **Argument**           | **Flag**   | Type  | Default | Advised Range | Description                                                                                                      |
| ---------------------- | ---------- | ----- | ------- | ------------- | ---------------------------------------------------------------------------------------------------------------- |
| Number of Neighbours   | ``--rg_k`` | int   | 40      | 20 - 50       | Neighbourhood for extending region.                                                                              |
| Similarity Threshold   | `--rg_st`  | float | 0.98    | 0.98 - 0.995  | How similar should the normals of 2 points be for them to be considered part of the<br>same region.              |
| Curvature Threshold    | `--rg_ct`  | float | 0.008   | 0.001 - 0.01  | How flat or bumpy is the region spanned by a point and its closest neighbours.                                   |
| Height Threshold Value | `--rg_h`   | float | 2       | 0 - 2.5       | Only consider objects ≥ to a specific height (useful to, e.g., exclude ground or small<br>objects like benches). |
### Visualization
The visualization of (sub)steps of the algorithms with rerun can be specified with the argument `--viz` that should take the form of `(ground,buildings,trees)` (including the desired visualizations). By default, all visualization is turned off.

## Repository structure

Note that the `data` folder contains the output files (out.laz + DTM) generated by running our code on the provided AHN5 file, using the default parameter values.

```
GEO1015-assignment-3
├── report
│   └── report.pdf 
│   └── source
|       └── (all .tex files)
├── data
│   └── out.laz (for given AHN5 tile)
│   └── dtm.tiff (for given AHN5 tile)
├── code
│   └── classification.py (integrates different classes)
│   └── csf.py (ground detection)
│   └── eigenvalue_classify.py (vegetation detection)
│   └── evaluation.py (standalone - compare files)
│   └── geo1015_hw03.py (main)
│   └── ransac.py (deprecated)
│   └── region_growing.py (building detection)
│   └── tune_buildings.py (standalone - loop to tune region growing)
│   └── utils.py (utilities - ex mycode.py)
│   └── viewcls.py 
│   └── wipecls.py
├── local (ignore)
├── .gitignore
└── README.md
```
