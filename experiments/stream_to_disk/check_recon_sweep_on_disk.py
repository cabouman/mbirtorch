"""Check on small scans that the two sweep scripts follow recon and keep their arrays consistent.

    python check_recon_sweep_on_disk.py
    python check_recon_sweep_on_disk.py --devices cuda:0 --compile

The script writes the sinogram of a phantom with noise to a temporary folder, for a cone-beam
scan and for a parallel-beam scan.  It runs ``recon_sweep_on_disk_cone.py`` and
``recon_sweep_on_disk_parallel.py`` and makes three checks with each.

  one slab  A sweep of one slab must give the result of ``recon`` with the same seed, the same
            weights, and the same stop rule.  It must also stop after the same number of
            iterations.  As a control, ``recon`` with another seed must differ from the sweep by
            more than the tolerance.  This shows that the comparison detects a difference.
  error     After a sweep of several slabs, the error sinogram in the work folder must equal
            the sinogram minus the projection of the output volume.  This holds only if the band
            of each slab holds every detector row that the slab touches.  The weighted squared
            error in the record of the last iteration must equal its value for this error
            sinogram.
  files     A sweep whose arrays are files of ``--work-dir`` must give the same output as a
            sweep whose arrays are in host memory.  The check uses two numbers of slabs.  On
            the CPU the two outputs must be equal.  On a GPU they must agree within the
            tolerance, because the GPU projections add their terms in an order that changes
            from run to run.
  order     On a GPU, the solver must use the kernel order in every visit of the runs above.  The
            projections on a CPU do not accept this order, so the check does not run on a CPU.

A sweep of several slabs does not give the result of ``recon`` after the same number of
iterations, so no check compares the two.  The study of the method showed on the CPU and on the
GPU that the sweep converges to the result of ``recon``.

The script prints one line for each check, and it ends with an error if a check fails.  By
default it runs on the CPU without torch.compile, which takes about one minute.  On a GPU it uses
larger scans, because mbirtorch uses the kernel order only for enough detector rows.
"""

import argparse
import contextlib
import io
import json
import os
import tempfile
import warnings

import numpy as np

import mbirtorch

import recon_sweep_on_disk_cone
import recon_sweep_on_disk_parallel
from make_synthetic_parallel_sinogram import phantom_band
from on_disk_common import apply_device_options
from on_disk_sweep import apply_model_options

CONE_SINOGRAM_SHAPE = (48, 32, 40)       # views, detector rows, detector channels
PARALLEL_SINOGRAM_SHAPE = (48, 24, 40)
GPU_SCALE = 8                            # the factor from these detector sizes to those of a run on a GPU
MAGNIFICATION = 2.0
FAN_RATIO = 0.28                         # radius of the default volume over the distance from the source to the axis
# The standard deviation of the noise, relative to the largest value of the sinogram.
NOISE_FRACTION = 0.01
SEED = 5                                 # seed of the partitions and of the order of the subsets
CONTROL_SEED = 6                         # seed of the control
ERROR_SLABS = (4, 3)                     # slabs of the error check, cone beam and parallel beam
FILE_SLABS = (2, 4)                      # numbers of slabs of the files check
SWEEP_ITERATIONS = 3                     # iterations of the error and files checks
# The stop threshold of the one-slab check, in percent.  It is larger than the default of recon,
# so that the stop rule ends both runs before their largest number of iterations.
ONE_SLAB_STOP_PCT = 2.0
TOLERANCE = 1e-4                         # largest accepted difference, relative to the largest value


def distances(num_channels):
    """Return the options for the two distances of a cone-beam scan with num_channels channels."""
    source_iso_dist = 0.5 * num_channels / MAGNIFICATION / FAN_RATIO      # ALU, with a detector pitch of 1
    return ['--source-detector-dist', repr(MAGNIFICATION * source_iso_dist), '--source-iso-dist', repr(source_iso_dist)]


def test_cases(scale):
    """Return the cases of the checks.  Each case has a name, the module of its script, the
    function of the script, the options of its geometry, its weights, and the shape of its
    sinogram.  scale multiplies the numbers of detector rows and channels."""
    cone_shape, parallel_shape = ((views, scale * rows, scale * channels)
                                  for views, rows, channels in (CONE_SINOGRAM_SHAPE, PARALLEL_SINOGRAM_SHAPE))
    return [('cone beam', recon_sweep_on_disk_cone, recon_sweep_on_disk_cone.recon_sweep_on_disk_cone,
             distances(cone_shape[2]), 'transmission', cone_shape),
            ('parallel beam', recon_sweep_on_disk_parallel, recon_sweep_on_disk_parallel.recon_sweep_on_disk_parallel,
             [], 'none', parallel_shape)]


def scan_model(script, options, sinogram_shape):
    """Return the model of the whole scan that the module script builds from options."""
    args = script.parse_args(options + ['--sino', 'unused', '--output', 'unused'])
    model = script.scan_model(args, sinogram_shape)
    apply_model_options(model, args)
    apply_device_options(model, args)
    return model


def make_sinogram(model, rng):
    """Return the projection of the phantom through model, with noise."""
    num_rows, num_cols, num_slices = (int(n) for n in model.get_params('recon_shape'))
    phantom = phantom_band(num_rows, num_cols, num_slices, 0, num_slices, model.torch_device)
    sino = np.asarray(model.forward_project(phantom))
    noise = NOISE_FRACTION * np.abs(sino).max() * rng.standard_normal(sino.shape)
    return (sino + noise).astype(np.float32)


def run_script(script, options):
    """Run the main function of the module script with the given options in this process, without
    its printout."""
    with contextlib.redirect_stdout(io.StringIO()):
        script.main(options)


def section_option(num_slices, num_slabs):
    """Return the option --slices-per-section that divides num_slices slices into num_slabs slabs."""
    return ['--slices-per-section', str(-(-num_slices // num_slabs))]


def read_npy_volume(path):
    """Return the volume of a .npy output with axes (row, col, slice)."""
    return np.transpose(np.load(path), (1, 2, 0))


def largest_difference(x, x_ref):
    """Return the largest difference between x and x_ref, relative to the largest value of x_ref."""
    return float(np.abs(x.astype(np.float64) - x_ref).max() / np.abs(x_ref).max())


def read_record(output_path):
    """Return the record of the run of output_path."""
    with open(os.path.splitext(output_path)[0] + '_progress.json') as f:
        return json.load(f)


def record_sq_error(record, error_sino, work_dir, has_weights):
    """Return the weighted squared error of error_sino over the rows that the record of the run
    counts.  The weights are those of the work folder."""
    weights = np.fromfile(os.path.join(work_dir, 'error_w.f32'), dtype=np.float32).reshape(error_sino.shape) \
        if has_weights else np.ones_like(error_sino)
    total = 0.0
    for (_slice_lo, _slice_hi, row_lo, _row_hi), count in zip(record['config']['plan'],
                                                              record['config']['counted_rows']):
        band = error_sino[:, row_lo:row_lo + count].astype(np.float64)
        total += float(np.sum(weights[:, row_lo:row_lo + count] * band * band))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--devices', default='cpu', help="device for every run (default %(default)s)")
    parser.add_argument('--compile', action='store_true', help='build the models with torch.compile')
    args = parser.parse_args()
    common = ['--devices', args.devices] + ([] if args.compile else ['--compile-off'])
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(SEED)
    on_gpu = args.devices != 'cpu'
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)
            print('    FAILED:', message)

    with tempfile.TemporaryDirectory() as folder:
        for (name, script, function, geometry, weights, shape), error_slabs in zip(
                test_cases(GPU_SCALE if on_gpu else 1), ERROR_SLABS):
            records = []
            options = geometry + common
            model = scan_model(script, options, shape)
            sino = make_sinogram(model, rng)
            sino_path = os.path.join(folder, 'sino.npy')
            np.save(sino_path, sino)
            num_slices = int(model.get_params('recon_shape')[2])
            run_options = options + ['--sino', sino_path, '--weights', weights, '--seed', str(SEED)]

            # one slab: the stop rule and the default largest number of iterations of recon.
            one_path = os.path.join(folder, 'one.npy')
            run_script(script, run_options + ['--output', one_path, '--stop-pct', str(ONE_SLAB_STOP_PCT)]
                       + section_option(num_slices, 1))
            x_sweep = read_npy_volume(one_path)
            recon_weights = None if weights == 'none' else mbirtorch.gen_weights(sino, weight_type=weights)
            results = {}
            for seed in (SEED, CONTROL_SEED):
                recon_model = scan_model(script, options, shape)
                with contextlib.redirect_stdout(io.StringIO()):
                    x_recon, recon_dict = recon_model.recon(
                        sino, weights=recon_weights, stop_threshold_change_pct=ONE_SLAB_STOP_PCT, print_logs=False,
                        logfile_path=None, rng=np.random.default_rng(seed))
                results[seed] = (np.asarray(x_recon), int(recon_dict['recon_params']['num_iterations']))
            difference = largest_difference(x_sweep, results[SEED][0])
            control = largest_difference(x_sweep, results[CONTROL_SEED][0])
            records.append(read_record(one_path))
            sweep_iterations, recon_iterations = len(records[-1]['iterations']), results[SEED][1]
            check(difference <= TOLERANCE, f'{name}, one slab: the largest difference from recon is {difference:.2e}')
            check(sweep_iterations == recon_iterations,
                  f'{name}, one slab: the sweep ran {sweep_iterations} iterations, and recon ran {recon_iterations}')
            check(control > TOLERANCE, f'{name}, one slab: the control differs by only {control:.2e}')
            print(f'{name}, one slab: volume {tuple(model.get_params("recon_shape"))}, {sweep_iterations} iterations '
                  f'as recon, largest difference from recon {difference:.1e}, control {control:.1e}')

            # error: the error sinogram in the work folder after a sweep of several slabs.
            work_dir = os.path.join(folder, 'work')
            error_path = os.path.join(folder, 'error.npy')
            sweep_model = scan_model(script, options, shape)
            with contextlib.redirect_stdout(io.StringIO()):
                record = function(sweep_model, sino_path, error_path, weights=None if weights == 'none' else weights,
                         max_iterations=SWEEP_ITERATIONS, stop_threshold_change_pct=0,
                         slices_per_section=-(-num_slices // error_slabs), work_dir=work_dir, seed=SEED,
                         keep_work_files=True)
            records.append(record)
            x_error = read_npy_volume(error_path)
            error_sino = np.fromfile(os.path.join(work_dir, 'error_e.f32'), dtype=np.float32).reshape(sino.shape)
            work_volume = np.transpose(np.fromfile(os.path.join(work_dir, 'error_x.f32'), dtype=np.float32)
                                       .reshape(num_slices, *x_error.shape[:2]), (1, 2, 0))
            expected = sino.astype(np.float64) - np.asarray(model.forward_project(x_error))
            difference = float(np.abs(error_sino - expected).max() / np.abs(sino).max())
            check(difference <= TOLERANCE, f'{name}, error: the error sinogram differs by {difference:.2e}')
            check(np.array_equal(work_volume, x_error), f'{name}, error: the output differs from the work volume')
            sq_error = record_sq_error(record, error_sino, work_dir, weights != 'none')
            sq_difference = abs(record['iterations'][-1]['weighted_sq_error'] - sq_error) / sq_error
            check(sq_difference <= TOLERANCE,
                  f'{name}, error: the weighted squared error of the record differs by {sq_difference:.2e}')
            print(f'{name}, error: after {SWEEP_ITERATIONS} iterations of {error_slabs} slabs, the error sinogram '
                  f'differs from the sinogram minus the projection of the output by {difference:.1e}, and the '
                  f'weighted squared error of the record by {sq_difference:.1e}')

            # files: the work folder against host memory.
            for num_slabs in FILE_SLABS:
                memory_path = os.path.join(folder, 'memory.npy')
                files_path = os.path.join(folder, 'files.npy')
                sweep = run_options + ['--max-iterations', str(SWEEP_ITERATIONS), '--stop-pct', '0'] \
                    + section_option(num_slices, num_slabs)
                run_script(script, sweep + ['--output', memory_path])
                run_script(script, sweep + ['--output', files_path, '--work-dir', work_dir])
                records += [read_record(memory_path), read_record(files_path)]
                x_memory, x_files = np.load(memory_path), np.load(files_path)
                difference = largest_difference(x_files, x_memory)
                same = difference <= TOLERANCE if on_gpu else np.array_equal(x_memory, x_files)
                check(same, f'{name}, files: {num_slabs} slabs give an output with --work-dir that differs by '
                            f'{difference:.2e}')
                print(f'{name}, files: with {num_slabs} slabs, the output with --work-dir differs from the output '
                      f'in host memory by {difference:.1e}')

            # order: the order of the sinograms in the solver.
            orders = [visit['kernel_order'] for record in records for entry in record['iterations']
                      for visit in entry['visits']]
            check(all(orders) or not on_gpu,
                  f'{name}, order: {orders.count(False)} of {len(orders)} visits did not use the kernel order')
            print(f'{name}, order: {orders.count(True)} of {len(orders)} visits used the kernel order')

    if failures:
        raise SystemExit(f'{len(failures)} check(s) failed')
    print('all checks passed')


if __name__ == '__main__':
    main()
