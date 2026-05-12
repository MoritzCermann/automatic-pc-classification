import laspy
from classification import *
from evaluation import *
import os

def run_tuning_loop_on_file(fpath, laz_fname):
    k_vals = [25, 30, 35, 40]
    st_vals = [0.96, 0.97, 0.98, 0.985, 0.99]
    ct_vals = [0.01, 0.02, 0.03, 0.04, 0.05]

    # Create folder
    if not os.path.exists("./building_tuning"):
        os.makedirs("./building_tuning")

    # Create log file
    log_fname = f"./building_tuning/tuning_{laz_fname}.txt"
    if not os.path.exists(log_fname):
        open(log_fname, "x")
    else:
        with open(log_fname, "w") as f:
            f.write("")

    # Load LAS file and building ground truth
    lazfile = laspy.read(fpath)
    las = crop(lazfile)
    gt_classes = np.array(las.classification)
    gt_building = np.where(gt_classes == 6, True, False)

    # Create the ground mask
    classification_workflow = ClassificationWorkflow(
        # Use the tuned CSF parameters
        csf_r=1,
        csf_iter=500,
        csf_ezmax=0.05,
        csf_g=0.7,
        csf_t=0.4,
        csf_eg=0.45,
        # Enable tuning mode
        tune_building_mode=True
    )
    viz = VisualizationSettings()
    classification_workflow.read_point_cloud(las)

    # Get ground mask (this does not depend on the building parameters)
    mask_ground, pt_height = classification_workflow.classify_ground(las.header, False)
    
    # Iterate through all value combinations, update best set
    largest_iou = (-np.inf, None, None, None)
    lowest_fp = (np.inf, None, None, None)
    for k in k_vals:
        for st in st_vals:
            for ct in ct_vals:
                print(f"Start with rg_k={k}, rg_st={st}, rg_ct={ct}")

                # Set the parameters
                classification_workflow.set_region_growing_parameters(k, st, ct)

                # Run building classification
                mask_building = classification_workflow.classify_buildings(mask_ground, pt_height, viz)

                # Merge with ground mask
                classes = classification_workflow.integrate_tune_building_mode(mask_ground, mask_building)

                # Final building mask
                out_building = np.where(classes == 6, True, False)

                # Output file for future reference
                las.classification = classes
                las.write(f"./building_tuning/{laz_fname}_out_k_{k}_st_{st}_ct_{ct}.laz")

                tp = np.where(gt_building & out_building)[0].shape[0]
                fp = np.where(~gt_building & out_building)[0].shape[0]
                tn = np.where(~gt_building & ~out_building)[0].shape[0]
                fn = np.where(gt_building & ~out_building)[0].shape[0]
                iou = round(tp / (tp + fp + fn), 4)

                info_str = f"TP: {tp}\nFP: {fp}\nTN: {tn}\nFN: {fn}\nIoU: {iou}"
                print(info_str)

                if iou > largest_iou[0]:
                    largest_iou = (iou, k, st, ct)

                if fp < lowest_fp[0]:
                    lowest_fp = (fp, k, st, ct)

                with open(log_fname, "a") as f:
                    f.write(f"rg_k={k}, rg_st={st}, rg_ct={ct}\n" + info_str + "\n---------------------\n")

                print("---------------------")

    print(f"HIGHEST IOU: IOU={largest_iou[0]} k={largest_iou[1]} st={largest_iou[2]} ct={largest_iou[3]}")
    print(f"LOWEST FP: FP={lowest_fp[0]} k={lowest_fp[1]} st={lowest_fp[2]} ct={lowest_fp[3]}")

if __name__ == "__main__":
    run_tuning_loop_on_file("./local/AHN5_C_192000_309000.laz", "AHN_large")
