import sys

import laspy

# Read the original LAS fileimport sys
if len(sys.argv) != 2:
    print("Usage: python classwiper.py <input_file>")
    sys.exit(1)

ifilename = sys.argv[1]
las = laspy.read(ifilename)

# Remove classification by setting all to 0
las.classification[:] = 0

# Check if RGB colors exist and remove them by setting to zero
if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
    las.red[:] = 0
    las.green[:] = 0
    las.blue[:] = 0

# Write to a new LAS file without classification and colors
ofilename = ifilename.replace(".laz", "_wiped.laz")
ofilename = ifilename.replace(".LAZ", "_wiped.LAZ")
print(ofilename)
# las.write(ofilename)
