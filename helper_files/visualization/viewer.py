import tifffile as tff
import napari
import numpy as np
import os
import matplotlib.pyplot as plt

# Define paths
ct_path = "/Users/williamleonheart/Documents/vesuvio/data/vesuvius-challenge-surface-detection/train_images/2290837.tif"
label_path = "/Users/williamleonheart/Documents/vesuvio/data/vesuvius-challenge-surface-detection/train_labels/2290837.tif"

# 1. Read the 3D Volumes
# tifffile automatically handles the multi-page 3D structure
volume_ct = tff.imread(ct_path)
volume_mask = tff.imread(label_path)

# 2. Perform the "Masked Volume" Operation
# This extracts the CT texture only where the mask is 1
masked_volume = volume_ct * (volume_mask > 0)

# 3. Launch napari
# Use the %gui magic if you are in a notebook to prevent crashing

viewer = napari.Viewer()

# 4. Add the layers to the viewer
viewer.add_image(volume_ct, name='Original CT', colormap='gray')
viewer.add_labels(volume_mask, name='Surface Mask')
viewer.add_image(masked_volume, name='Extracted Papyrus', colormap='magma')

# Optional: Set to 3D view mode immediately
viewer.dims.ndisplay = 3