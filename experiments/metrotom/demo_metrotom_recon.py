import os
import time
import numpy as np
import torch
import mbirtorch
from mbirtorch.preprocess import metrotom

# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
# The scan folder: the folder that contains 0_reco_dll.log and UncorrectedSingle.uint16.
scan_dir = ('/depot/bouman/data/ORNL/metrotom/heat_exchanger_real_scans/heat_exchanger_40mm_Giroids_41.23umRes/'
            'M0714 - 316H Giroid #40C# 8 ImgAvg 2026-10-8 10-8-1')
downsample_factor = (2, 2)        # detector (rows, channels) block averaging
subsample_view_factor = 1         # keep every n-th view
sharpness = 1.0
snr_db = 35.0
max_iterations = 15
gpu_model = 'A100'                # the GPUs the job runs on, for the memory and time estimate
output_path = None                # e.g. './output/metrotom_recon.h5'; None skips saving
show_viewer = True

# ----------------------------------------------------------------------------------------------
# 1. Sinogram and cone-beam model with the geometry from the scanner log
# ----------------------------------------------------------------------------------------------
sino, ct_model = metrotom.get_sino_and_model(scan_dir, downsample_factor=downsample_factor,
                                             subsample_view_factor=subsample_view_factor)

# ----------------------------------------------------------------------------------------------
# 2. Regularization and reconstruction
# ----------------------------------------------------------------------------------------------
ct_model.set_params(sharpness=sharpness, snr_db=snr_db)

t0 = time.time()
num_gpus = torch.cuda.device_count()
fits = True
if num_gpus > 0:
    estimate = mbirtorch.estimate_resources(ct_model, gpu_model=gpu_model, num_gpus=num_gpus,
                                            max_iterations=max_iterations)
    print(estimate)
    fits = estimate.recon.fits is not False      # an unknown answer runs the full reconstruction
if fits:
    recon, recon_dict = ct_model.recon(sino, max_iterations=max_iterations)
else:
    recon, recon_dict = ct_model.recon_split_sino(sino, max_iterations=max_iterations)
recon = np.asarray(recon)
print(f'Reconstruction {recon.shape} in {time.time() - t0:.1f} s; min {recon.min():.4f}, max {recon.max():.4f}')

# ----------------------------------------------------------------------------------------------
# 3. Optional: save the reconstruction
# ----------------------------------------------------------------------------------------------
if output_path is not None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ct_model.save_recon_hdf5(output_path, recon, recon_dict)
    print(f'Reconstruction saved to {output_path}')

# ----------------------------------------------------------------------------------------------
# 4. View the reconstruction
# ----------------------------------------------------------------------------------------------
if show_viewer:
    mbirtorch.slice_viewer(recon, data_dicts=[recon_dict], vmin=0.0, vmax=0.1,
                           title='Metrotom cone-beam MBIR reconstruction')
