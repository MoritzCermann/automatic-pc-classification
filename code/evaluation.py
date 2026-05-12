import numpy as np
import matplotlib.pyplot as plt
import laspy

from utils import *

def confusion_matrix(out_classes, gt_classes):
    """
    Creates a confusion matrix between classes ground, building, and "everything else".
    
    :param out_classes: dictionary containing the truth masks for ground, building, and remaining
        classifications for the 
    :param gt_classes: Description
    :return: The confusion matrix as a numpy array
    """

    # We need to consider ground (2), buildings (6), and group all remaining classes together:
    #              | ground | buildings | other
    #   ground     |        |           |
    #   buildings  |        |           |
    #   other      |        |           |
    return np.array([
        [
            get_count("ground", "ground", out_classes, gt_classes),
            get_count("ground", "buildings", out_classes, gt_classes),
            get_count("ground", "other", out_classes, gt_classes)
        ],
        [
            get_count("buildings", "ground", out_classes, gt_classes),
            get_count("buildings", "buildings", out_classes, gt_classes),
            get_count("buildings", "other", out_classes, gt_classes)
        ],
        [
            get_count("other", "ground", out_classes, gt_classes),
            get_count("other", "buildings", out_classes, gt_classes),
            get_count("other", "other", out_classes, gt_classes)
        ]
    ])

def get_class_masks(las_fname, crop_las=True):
    """
    Creates a dictionary containing the truth masks for ground, building, and remaining
    classifications, for a given LAS file.
    
    :param las_fname: The name of the LAS file
    :param crop: Whether to crop the file
    :return: Dictionary containing the truth masks
    """

    las = laspy.read(las_fname)
    if crop_las:
        las = crop(las)
    
    classes = np.array(las.classification)
    return {
        "ground": np.where(classes == 2, True, False),
        "buildings": np.where(classes == 6, True, False),
        "other": np.where((classes != 2) & (classes != 6), True, False),
    }

def get_count(cat_A, cat_B, classes_A, classes_B):
    """
    Counts how many points have category A in classes A and category B in classes B.
    
    :param cat_A: Category/classification name A
    :param cat_B: Category/classification name B
    :param classes_A: One class array A
    :param classes_B: The other class array B
    :return: The count of points where both conditions hold
    """

    return np.where(classes_A[cat_A] & classes_B[cat_B])[0].shape[0]

def calc_class_iou(ground_truth, prediction):
    """
    Calculate like this: Class IoU = TP / (TP + FP + FN)
    Or like this: https://stackoverflow.com/questions/49338166/python-intersection-over-union
    :param ground_truth: (boolean nparray) Ground truth mask for a specific class
    :param prediction:  (boolean nparray) Prediction mask for a specific class
    :return:
    """
    overlap = ground_truth & prediction  # Logical AND
    union = ground_truth | prediction  # Logical OR

    iou = overlap.sum() / float(union.sum())
    return iou

def calculate_metrics(las_out_fname, las_gt_fname, crop_out_file=False, crop_gt_file=True):
    """
    Calculate the metrics of the ground and building classes for the given LAS files.
    
    :param las_out_fname: The filename of the LAS file containing classifications
    :param las_gt_fname: The filename of the original ground truth LAS file
    :param crop_out_file: Whether to crop the LAS file containing classifications
    :param crop_gt_file: Whether to crop the original ground truth LAS file
    """

    # Get all class masks
    print(f"Calculating metrics for files {las_out_fname} (prediction) and {las_gt_fname} (ground truth)")
    out_classes = get_class_masks(las_out_fname, crop_out_file)
    gt_classes = get_class_masks(las_gt_fname, crop_gt_file)

    # Create confusion matrix
    confusion_mat = confusion_matrix(out_classes, gt_classes)
    print("-----")
    print("Confusion matrix:")
    print("pred \\ ground truth | ground | buildings | other |")
    print(f"ground              |", confusion_mat[0,:])
    print(f"buildings           |", confusion_mat[1,:])
    print(f"other               |", confusion_mat[2,:])

    # We should only calculate the metrics for ground and buildings
    classes_calc = {
        "ground": 0,
        "buildings": 1,
        "other": 2
    }
    for cname, cidx in classes_calc.items():
        print("-----")
        print(f"For class {cname}, the metrics are:")

        # N samples of class C
        n_of_class = np.sum(confusion_mat[:, cidx])
        print(f"# samples of {cname}:", n_of_class)

        # N samples classified as class C
        n_classified_as = np.sum(confusion_mat[cidx, :])
        print(f"# classified as {cname}:", n_classified_as)

        # N samples correctly classified of class C
        n_correct_class = confusion_mat[cidx, cidx]
        print(f"# correctly classified as {cname}:", n_correct_class)

        print("--")

        # Calculate IoU
        iou = calc_class_iou(gt_classes[cname], out_classes[cname])
        print("IoU:", round(iou, 2))

        # Producer's accuracy
        # Correct classifications for class C / Sum samples of class C
        producers_acc = n_correct_class / n_of_class
        print("Producer's accuracy:", round(producers_acc, 2))

        # Errors of omission
        # Misclassifications for class C / Sum samples of class C
        errors_omission = 1 - producers_acc
        print("Errors of omission:", round(errors_omission, 2))

        # User's accuracy
        # Correct for class C / Sum samples classified as C
        users_acc = round(n_correct_class / n_classified_as, 2)
        print("User's accuracy:", round(users_acc, 2))

        # Errors of commission
        # Incorrect for class C / Sum samples classified as C
        errors_commission = 1 - users_acc
        print("Errors of commission:", round(errors_commission, 2))

def main():
    calculate_metrics("./data/out.laz", "./local/AHN5_C_192000_309000.laz")

if __name__ == "__main__":
    main()