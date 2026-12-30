"""Reconstruct a large circular cone-beam scan by MBIR with the exact slab sweep.

This script is for a scan whose MBIR reconstruction does not fit on the GPU as a whole.  The
volume, the error sinogram, the weights, and the Hessian diagonal stay in host memory, or in
files of ``--work-dir`` if host memory is too small.  In each iteration, the script visits the
slabs of slices in order and runs one iteration of the solver of ``recon`` on each slab, from
the band of detector rows that the slab touches.  The result converges to the result of
``ConeBeamModel.recon`` of the whole scan.  ``on_disk_sweep.py`` describes the method.

    python recon_sweep_on_disk_cone.py --sino sino.npy --source-detector-dist 5080 --source-iso-dist 2540 \
        --output recon.h5 --work-dir /scratch/work

The function ``recon_sweep_on_disk_cone`` does the reconstruction.  It takes the
``ConeBeamModel`` of the whole scan, so that it can become a method of the model.

Inputs.  The sinogram file and the geometry options are those of ``recon_direct_on_disk_cone.py``.
``--weights`` is ``none``, a weight type of ``gen_weights`` computed for each band, or a file of
weights with the shape of the sinogram.

Slabs.  ``--slices-per-section`` sets the largest number of slices of a slab.  Without it, the
script uses the smallest number of slabs for which the memory check of the package accepts the
MBIR reconstruction of every slab on the GPU, with its sinograms in the kernel order (see
on_disk_sweep.py).  On a device that is not a GPU, ``--slices-per-section`` is required.

Iterations.  The script stops when the relative change of the volume in one iteration is below
``--stop-pct``, or after ``--max-iterations`` iterations.  These options have the defaults of
``recon``.  Thin slabs need more iterations than ``recon``, because a ray crosses the slices of
several slabs.

Output.  The output file has the layout of the output of ``recon_direct_on_disk_cone.py``.  The
script writes it after the last iteration.  A record beside the output,
``<output name>_progress.json``, holds the settings and, for each iteration, the change of the
volume, the weighted squared error, the time, and the peak memory of the GPU and of the host.
on_disk_sweep.py lists the other entries.  The script cannot resume an interrupted run.

Limits.  Every slab runs on one device.  The script supports circular scans only.
"""

import argparse

# on_disk_common sets the allocator option of torch, so this import comes before that of torch.
from on_disk_common import add_device_arguments, add_input_arguments, apply_device_options, read_sinogram_shape
from on_disk_sweep import add_sweep_arguments, apply_model_options, check_one_device, recon_sweep_on_disk, \
    sweep_keywords
from recon_direct_on_disk_cone import add_geometry_arguments, part_model, require_distances, scan_model, slab_plan

import numpy as np

# The name of a part of the run in the messages and in the help texts.
PART_NAME = 'slab'
# The name of the method in the attributes of an HDF5 output.
METHOD = 'MBIR by the exact slab sweep (recon_sweep_on_disk_cone.py)'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    add_input_arguments(p)
    add_geometry_arguments(p)
    add_sweep_arguments(p)
    add_device_arguments(p, PART_NAME)
    args = p.parse_args(argv)
    require_distances(p, args)
    check_one_device(args)
    return args


def recon_sweep_on_disk_cone(model, sino_file, output_file, **keywords):
    """Reconstruct a circular cone-beam scan by MBIR with the exact slab sweep, from the sinogram
    file sino_file to the output file output_file, and return the record of the run.

    model is the ConeBeamModel of the whole scan.  Its regularization, its devices, and the margin
    of its memory check apply to every slab.  The keywords are those of
    on_disk_sweep.recon_sweep_on_disk, such as weights, max_iterations, slices_per_section, and
    work_dir."""
    z_shifts = np.asarray(model.get_params('view_params_array'))[:, 1]
    if np.ptp(z_shifts) > 0:
        raise SystemExit('recon_sweep_on_disk_cone supports circular scans only')
    return recon_sweep_on_disk(model, sino_file, output_file, lambda count: slab_plan(model, count),
                               lambda *part: part_model(model, *part), PART_NAME, METHOD, **keywords)


def main(argv=None):
    args = parse_args(argv)
    model = scan_model(args, read_sinogram_shape(args.sino, args.dataset))
    apply_model_options(model, args)
    apply_device_options(model, args)
    recon_sweep_on_disk_cone(model, args.sino, args.output, **sweep_keywords(args))


if __name__ == '__main__':
    main()
