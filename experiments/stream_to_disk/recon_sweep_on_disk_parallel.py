"""Reconstruct a large parallel-beam scan by MBIR with the exact slab sweep.

This script is for a scan whose MBIR reconstruction does not fit on the GPU as a whole.  The
volume, the error sinogram, the weights, and the Hessian diagonal stay in host memory, or in
files of ``--work-dir`` if host memory is too small.  In each iteration, the script visits the
slabs of slices in order and runs one iteration of the solver of ``recon`` on each slab.  In
parallel beam, detector row r gives slice r, so the band of a slab is its own range of rows.
The result converges to the result of ``ParallelBeamModel.recon`` of the whole scan, with no
seam.  ``on_disk_sweep.py`` describes the method.

    python recon_sweep_on_disk_parallel.py --sino sino.npy --angles angles.npy --weights transmission \
        --output recon.h5 --work-dir /scratch/work

The function ``recon_sweep_on_disk_parallel`` does the reconstruction.  It takes the
``ParallelBeamModel`` of the whole scan, so that it can become a method of the model.

Inputs.  The sinogram file and the angles are those of ``recon_on_disk_parallel.py``.
``--weights`` is ``none``, a weight type of ``gen_weights`` computed for each band, or a file of
weights with the shape of the sinogram.

Slabs.  ``--slices-per-section`` sets the largest number of slices of a slab.  Without it, the
script uses the smallest number of slabs for which the memory check of the package accepts the
MBIR reconstruction of every slab on the GPU, with its sinograms in the kernel order (see
on_disk_sweep.py).  On a device that is not a GPU, ``--slices-per-section`` is required.

Iterations.  The script stops when the relative change of the volume in one iteration is below
``--stop-pct``, or after ``--max-iterations`` iterations.  These options have the defaults of
``recon``.  The number of iterations that thin slabs need in parallel beam has not been
measured.

Output.  The output file has the layout of the output of ``recon_on_disk_parallel.py``.  The
script writes it after the last iteration.  A record beside the output,
``<output name>_progress.json``, holds the settings and, for each iteration, the change of the
volume, the weighted squared error, the time, and the peak memory of the GPU and of the host.
on_disk_sweep.py lists the other entries.  The script cannot resume an interrupted run.

Limits.  Every slab runs on one device.
"""

import argparse

# on_disk_common sets the allocator option of torch, so this import comes before that of torch.
from on_disk_common import (
    add_angle_arguments, add_device_arguments, add_input_arguments, apply_device_options, read_sinogram_shape)
from on_disk_sweep import add_sweep_arguments, apply_model_options, check_one_device, recon_sweep_on_disk, \
    sweep_keywords
from recon_on_disk_parallel import DEFAULT_ANGLE_SPAN_DEG, band_model, band_plan, scan_model

# The name of a part of the run in the messages and in the help texts.
PART_NAME = 'slab'
# The name of the method in the attributes of an HDF5 output.
METHOD = 'MBIR by the exact slab sweep (recon_sweep_on_disk_parallel.py)'
# The rows of the model of a slab are its own slices, with no rows past its ends.
HALF_OVERLAP = 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    src = add_input_arguments(p)
    add_angle_arguments(src, DEFAULT_ANGLE_SPAN_DEG)
    add_sweep_arguments(p)
    add_device_arguments(p, PART_NAME)
    args = p.parse_args(argv)
    check_one_device(args)
    return args


def recon_sweep_on_disk_parallel(model, sino_file, output_file, **keywords):
    """Reconstruct a parallel-beam scan by MBIR with the exact slab sweep, from the sinogram file
    sino_file to the output file output_file, and return the record of the run.

    model is the ParallelBeamModel of the whole scan.  Its regularization, its devices, and the
    margin of its memory check apply to every slab.  The keywords are those of
    on_disk_sweep.recon_sweep_on_disk, such as weights, max_iterations, slices_per_section, and
    work_dir."""
    num_rows = int(model.get_params('sinogram_shape')[1])
    return recon_sweep_on_disk(model, sino_file, output_file, lambda count: band_plan(num_rows, count, HALF_OVERLAP),
                               lambda *part: band_model(model, *part), PART_NAME, METHOD, **keywords)


def main(argv=None):
    args = parse_args(argv)
    model = scan_model(args, read_sinogram_shape(args.sino, args.dataset))
    apply_model_options(model, args)
    apply_device_options(model, args)
    recon_sweep_on_disk_parallel(model, args.sino, args.output, **sweep_keywords(args))


if __name__ == '__main__':
    main()
