"""Write the sinogram of a VoluMax scan to a .npy file, one batch of views at a time.

    python make_volumax_sinogram.py SCAN_DIR sino.npy
    python make_volumax_sinogram.py SCAN_DIR small.npy --downsample 4,4 --view-step 4 --check

SCAN_DIR is the scan folder, which holds ``AcquisitionParameters.json``.  The script computes the
sinogram of ``mbirtorch.preprocess.volumax.get_sino_and_model``, with the same steps and defaults.
get_sino_and_model holds the whole scan in host memory.  This script holds a few batches of views
at a time, so it can convert a scan that is larger than host memory.

Beside the sinogram, the script writes the view angles, ``<stem>_angles.npy``, and a record,
``<stem>_geometry.json``.  The record holds the geometry, the statistics of the sinogram, and the
geometry options of the cone-beam scripts of this folder in the entry 'script_options'.

With ``--check``, the script also computes the sinogram with get_sino_and_model, and it stops with
an error if the two sinograms or the two models differ.  get_sino_and_model holds the whole scan in
host memory, so use --check only with a small cut of a scan.
"""

import argparse
import contextlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# recon_direct_on_disk_cone imports on_disk_common, which sets the allocator option of torch, so this
# import comes before that of torch.
import recon_direct_on_disk_cone

import numpy as np

import mbirtorch.preprocess as mtp
from mbirtorch.preprocess import volumax

# The defaults of get_sino_and_model.
DEFAULT_MIN_TRANSMISSION = 1e-4
DEFAULT_BACKGROUND_OFFSET = 'per_view'
DEFAULT_THREADS = 8
# The number of views that the script converts at one time.
DEFAULT_BATCH_VIEWS = 64
# The largest accepted difference between the sinogram of this script and that of get_sino_and_model,
# relative to the largest value of the sinogram.
CHECK_TOLERANCE = 1e-6
# The model parameters that --check compares.  The view parameters hold the view angles.
CHECKED_PARAMS = ('sinogram_shape', 'source_detector_dist', 'source_iso_dist', 'delta_det_channel', 'delta_det_row',
                  'det_channel_offset', 'det_row_offset', 'delta_voxel', 'recon_slice_offset', 'recon_shape',
                  'view_params_array')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('scan_dir', help='VoluMax scan folder (holds AcquisitionParameters.json)')
    p.add_argument('output', help='sinogram file (.npy)')
    p.add_argument('--downsample', default='1,1', metavar='ROWS,CHANNELS',
                   help='average blocks of this many rows and channels (default %(default)s)')
    p.add_argument('--view-step', type=int, default=1, help='keep every n-th view (default %(default)s)')
    p.add_argument('--min-transmission', type=float, default=DEFAULT_MIN_TRANSMISSION,
                   help='raise transmission values below this value to it (default %(default)s)')
    p.add_argument('--background-offset', default=DEFAULT_BACKGROUND_OFFSET, choices=('per_view', 'none'),
                   help='background offset correction (default %(default)s)')
    p.add_argument('--batch-views', type=int, default=DEFAULT_BATCH_VIEWS,
                   help='views converted at one time (default %(default)s)')
    p.add_argument('--threads', type=int, default=DEFAULT_THREADS,
                   help='threads that read the projections (default %(default)s)')
    p.add_argument('--check', action='store_true', help='compare with get_sino_and_model (small scans only)')
    args = p.parse_args(argv)
    args.downsample = tuple(int(n) for n in args.downsample.split(','))
    if os.path.splitext(args.output)[1].lower() != '.npy':
        p.error('the output must be a .npy file')
    return args


def scan_geometry(args):
    """Return the parameters of the scan from load_scans_and_params, the geometry, the arguments
    of the model, the arguments of set_params, and the detector rotation in radians."""
    _no_images, params = volumax.load_scans_and_params(args.scan_dir, subsample_view_factor=args.view_step,
                                           downsample_factor=args.downsample, min_transmission=args.min_transmission,
                                           load_scans=False)
    geometry = volumax.compute_geometry(params)
    cone_beam_params, optional_params = volumax.convert_volumax_to_mbirtorch_params(
        params, geometry, downsample_factor=args.downsample)
    det_rotation = optional_params.pop('det_rotation')
    return params, geometry, cone_beam_params, optional_params, det_rotation


def script_options(cone_beam_params, optional_params, angles_path):
    """Return the geometry options of the cone-beam scripts of this folder that give the model of
    the scan."""
    options = ['--source-detector-dist', repr(cone_beam_params['source_detector_dist']),
               '--source-iso-dist', repr(cone_beam_params['source_iso_dist']), '--angles', angles_path]
    for name in ('delta_det_channel', 'delta_det_row', 'det_channel_offset', 'det_row_offset', 'delta_voxel',
                 'recon_slice_offset'):
        options += ['--' + name.replace('_', '-'), repr(optional_params[name])]
    for name in ('alu_unit', 'alu_value'):
        options += ['--param', f'{name}={json.dumps(optional_params[name])}']
    return options


def convert(args, params, sinogram_shape, det_rotation):
    """Write the sinogram to args.output, and return its statistics."""
    num_rows, num_cols = params['num_det_rows'], params['num_det_channels']
    image_dir = Path(args.scan_dir).expanduser() / 'Projections' / 'Images'
    files = [image_dir / f'Projection_{int(i):05d}.float32' for i in params['view_ids']]
    output = np.lib.format.open_memmap(args.output, mode='w+', dtype=np.float32, shape=tuple(sinogram_shape))
    blank = np.ones((1,) + tuple(sinogram_shape[1:]), dtype=np.float32)
    dark = np.zeros_like(blank)
    stats = {'min': np.inf, 'max': -np.inf, 'sum': 0.0, 'clipped_values': 0, 'read_seconds': 0.0,
             'compute_seconds': 0.0}

    def read(view):
        return volumax.read_projection(files[view], num_rows, num_cols, downsample_factor=args.downsample,
                                       min_transmission=args.min_transmission)

    def read_batch(lo, hi):
        return list(pool.map(read, range(lo, hi)))

    starts = list(range(0, len(files), args.batch_views))
    with ThreadPoolExecutor(max_workers=args.threads) as pool, ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(read_batch, 0, min(args.batch_views, len(files)))
        for b, lo in enumerate(starts):
            hi = min(lo + args.batch_views, len(files))
            t_wait = time.time()
            obj = np.stack(pending.result())
            stats['read_seconds'] += time.time() - t_wait
            if b + 1 < len(starts):
                pending = reader.submit(read_batch, hi, min(hi + args.batch_views, len(files)))
            t_compute = time.time()
            stats['clipped_values'] += int(np.count_nonzero(obj <= args.min_transmission))
            # scan_to_sino prints a line for each call.
            with contextlib.redirect_stdout(io.StringIO()):
                sino = mtp.scan_to_sino(obj, blank, dark, (), det_rotation=det_rotation, batch_size=hi - lo)
            if args.background_offset != 'none':
                sino = mtp.correct_background_offset(sino, option=args.background_offset)
            output[lo:hi] = sino
            stats['min'] = min(stats['min'], float(sino.min()))
            stats['max'] = max(stats['max'], float(sino.max()))
            stats['sum'] += float(sino.sum(dtype=np.float64))
            stats['compute_seconds'] += time.time() - t_compute
            print(f'views {lo} to {hi - 1} of {len(files)}', flush=True)
    output.flush()
    del output
    stats['mean'] = stats.pop('sum') / float(np.prod(sinogram_shape))
    return {name: (round(value, 1) if name.endswith('seconds') else value) for name, value in stats.items()}


def check(args, model_params):
    """Compare the output with the sinogram of get_sino_and_model, and compare model_params with
    the parameters of its model.  Return the largest relative difference of the sinograms."""
    with contextlib.redirect_stdout(io.StringIO()):
        sino_ref, model_ref, _metadata = volumax.get_sino_and_model(
            args.scan_dir, downsample_factor=args.downsample, subsample_view_factor=args.view_step,
            min_transmission=args.min_transmission,
            background_offset=None if args.background_offset == 'none' else args.background_offset,
            num_workers=args.threads, verbose=0)
    sino = np.load(args.output, mmap_mode='r')
    if sino.shape != sino_ref.shape:
        raise SystemExit(f'check failed: shape {sino.shape} differs from {sino_ref.shape}')
    difference = float(np.abs(sino - sino_ref).max() / np.abs(sino_ref).max())
    failures = [] if difference <= CHECK_TOLERANCE else [f'the sinograms differ by {difference:.2e}']
    for name in CHECKED_PARAMS:
        ours, theirs = model_params[name], model_ref.get_params(name)
        if not np.allclose(np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)):
            failures.append(f'{name} is {ours} here and {theirs} in get_sino_and_model')
    if failures:
        raise SystemExit('check failed: ' + '; '.join(failures))
    return difference


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    params, geometry, cone_beam_params, optional_params, det_rotation = scan_geometry(args)
    sinogram_shape = cone_beam_params['sinogram_shape']
    stem = os.path.splitext(args.output)[0]
    angles_path = stem + '_angles.npy'
    angles = cone_beam_params['angles']
    np.save(angles_path, angles)
    stats = convert(args, params, sinogram_shape, det_rotation)

    # The model that the cone-beam scripts build from the options.
    options = script_options(cone_beam_params, optional_params, os.path.abspath(angles_path))
    model = recon_direct_on_disk_cone.scan_model(
        recon_direct_on_disk_cone.parse_args(options + ['--sino', args.output, '--output', stem + '.h5']),
        sinogram_shape)
    model_params = {name: model.get_params(name) for name in CHECKED_PARAMS}
    record = {'scan_dir': str(args.scan_dir), 'output': args.output, 'downsample': args.downsample,
              'view_step': args.view_step, 'min_transmission': args.min_transmission,
              'background_offset': args.background_offset, 'det_rotation': det_rotation,
              'geometry': {name: float(value) if isinstance(value, (float, np.floating)) else value
                           for name, value in geometry.items()},
              'model': {name: np.asarray(value).tolist() for name, value in model_params.items()
                        if name != 'view_params_array'},
              'angles_deg_first_last': [float(np.rad2deg(angles[0])), float(np.rad2deg(angles[-1]))],
              'statistics': stats,
              'script_options': options}
    if args.check:
        record['check_difference'] = check(args, model_params)
        print(f'check passed: the sinograms differ by {record["check_difference"]:.1e}, and the models agree')
    record['seconds'] = round(time.time() - t_start, 1)
    with open(stem + '_geometry.json', 'w') as f:
        json.dump(record, f, indent=1)
    print(f'wrote {args.output} {tuple(sinogram_shape)}, {angles_path}, and {stem}_geometry.json in '
          f'{record["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
