import sys

import laspy
import numpy as np

# Read the original LAS file
if len(sys.argv) != 2:
    print("Usage: python viewcls.py <input_file>")
    sys.exit(1)

# Read the LAS file
ifilename = sys.argv[1]
las = laspy.read(ifilename)

# Extract classifications
classifications = las.classification

# Calculate unique classes and their counts
unique_classes, counts = np.unique(classifications, return_counts=True)

# Print distribution
for cls, count in zip(unique_classes, counts):
    print(f"Classification {cls}: {count} points")
