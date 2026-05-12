# -- geo1015.2025.hw03

import argparse
import sys
import laspy
from classification import *

def main():
    parser = argparse.ArgumentParser(description="My GEO1015.2025 hw03")

    parser.add_argument("inputfile",
                        help="Input file (required)")

    # Arguments for CSF
    parser.add_argument("--csf_r", type=float, default=1.5,
                        help="CSF grid resolution")
    parser.add_argument("--csf_iter", type=int, default=500,
                        help="CSF maximum iterations")
    parser.add_argument("--csf_ezmax", type=float, default=0.05,
                        help="CSF tolerance espilon_zmax to stop the iterations if the displacement of all particles is less than e_zmax")
    parser.add_argument("--csf_g", type=float, default=0.7,
                        help="CSF gravity")
    parser.add_argument("--csf_t", type=float, default=0.7,
                        help="CSF tension")
    parser.add_argument("--csf_eg", type=float, default=0.45,
                        help="CSF epsilon ground tolerance to classify points as ground")


    # Arguments for Region growing parameters
    parser.add_argument("--rg_k", type=int, default=40,
                        help="Region growing - number of neighbors")
    parser.add_argument("--rg_st", type=float, default=0.98,
                        help="Region growing - similarity threshold")
    parser.add_argument("--rg_ct", type=float, default=0.008,
                        help="Region growing - curvature threshold")
    parser.add_argument("--rg_h", type=float, default=2,
                        help="Region growing - minimum height (from ground) threshold")


    # Arguments for Buildings general parameters
    parser.add_argument("--b_unr", type=bool, default=False,
                        help="Buildings - number of returns (if it should be used)")
    parser.add_argument("--b_nr", type=float, default=2,
                        help="Buildings - number of returns")


    # Arguments for Vegetation general parameters
    parser.add_argument("--v_uh", type=bool, default=True,
                        help="Vegetation - height threshold (if it should be used)")
    parser.add_argument("--v_vh", type=float, default=2.0,
                        help="Vegetation - height threshold value")
    parser.add_argument("--v_pr", type=bool, default=True,
                        help="Vegetation - if a point is classified as both vegetation and building, assign vegetation")


    # Arguments for Eigenvalue region growing parameters
    parser.add_argument("--eig_rg_k", type=int, default=96,
                        help="Eigenvalue (Region Growing) - number of neighbours")
    parser.add_argument("--eig_rg_t", type=float, default=0.1,
                        help="Eigenvalue (Region Growing) - threshold")
    parser.add_argument("--eig_rg_ms", type=int, default=2000,
                        help="Eigenvalue (Region Growing) - minimum size")

    parser.add_argument("--viz", type=str, default="",
                        help="(ground,buildings,trees) Visualize the results with Rerun (mostly CSF related)")

    # Run the code with the given args
    run_with_args(parser.parse_args())


def run_with_args(args):
    # Read the file
    try:
        lazfile = laspy.read(args.inputfile)
        # example: https://laspy.readthedocs.io/en/latest/examples.html
    except Exception as e:
        print(e)
        sys.exit()

    laz_crop = crop(lazfile)
    print("start")
    classification_workflow = ClassificationWorkflow(
        # Arguments for CSF
        csf_r=args.csf_r,
        csf_iter=args.csf_iter,
        csf_ezmax=args.csf_ezmax,
        csf_g=args.csf_g,
        csf_t=args.csf_t,
        csf_eg=args.csf_eg,
        # Region growing parameters
        rg_k=args.rg_k,
        rg_similarity_threshold=args.rg_st,
        rg_curvature_threshold=args.rg_ct,
        rg_height=args.rg_h,
        # Buildings general parameters
        bdg_use_n_returns_threshold=args.b_unr,
        bdg_n_returns_threshold=args.b_nr,
        # Vegetation general parameters
        vg_use_height_threshold=args.v_uh,
        vg_height_threshold=args.v_vh,
        vg_prioritize=args.v_pr,
        # Eigenvalue region growing parameters
        eig_rg_k=args.eig_rg_k,
        eig_rg_threshold=args.eig_rg_t,
        eig_rg_min_size=args.eig_rg_ms
    )
    to_visualize = args.viz.split(',')
    if "ground" in to_visualize:
        g = True
    else:
        g = False
    if "buildings" in to_visualize:
        b = True
    else:
        b = False
    if "trees" in to_visualize:
        t = True
    else:
        t = False
    viz = VisualizationSettings(g, b, t)

    classes = classification_workflow.classify_all(laz_crop, viz)
    
    laz_crop.classification = classes
    laz_crop.write("./data/out.laz")
    print("done")


if __name__ == "__main__":
    main()
