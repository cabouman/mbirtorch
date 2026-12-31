"""Code that the reconstruction scripts of this folder share.

Each reconstruction script of this folder reconstructs a scan in parts.  A part is a range of
slices.  The two one-pass parallel-beam scripts call a part a band, and the other scripts call it
a slab.  A one-pass script writes each part to the output file before it continues.  This module
holds what does not depend on the geometry or on the reconstruction method: the options that the
scripts share, the reader of the sinogram file, the weights and the regularization of the MBIR
scripts, the writer of the output file, the progress file, the choice of the number of parts, the
loop over the parts, and the direct reconstruction by parts.  The sweep scripts use only some of
this code, and on_disk_sweep.py holds the rest of their code.
"""

import hashlib
import json
import math
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# torch's caching allocator holds memory it is not using.  This setting lets it return
# that memory and was measured to halve the reserve at no time cost.  That measurement is of the
# parallel-beam reconstruction, and the effect on FDK has not been measured.  The setting must
# be in the environment before torch is imported, so a script imports this module before torch.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mbirtorch  # noqa: E402
from mbirtorch.utilities import _recon_attributes  # noqa: E402

GB = 1e9
GiB = 1024 ** 3
FLOAT_BYTES = 4
# The number of threads that read and write a file.  A disk test on gilbreth scratch moved
# 0.82 GiB/s with 8 threads and 0.65 GiB/s with 1 thread.
DEFAULT_IO_THREADS = 8
VOLUME_NDIM = 3
# Bands are written to disk in slabs of this many slices.  A slab of a 4096 x 4096 volume
# is 4.3 GB.
WRITE_SLAB = 64
# The package uses a smaller margin, 0.15.  In a test of FDK by slabs on H100 GPUs, the margin of
# the package accepted a slab that ran out of memory.  This margin rejects the two slabs that
# ran out of memory in that test, and it accepts the three slabs that finished.
DEFAULT_MARGIN = 0.3
# These model parameters do not change the result, so the progress file does not record them.
UNRECORDED_PARAMS = ('verbose',)
# These file types hold weights.  Any other value of the weights is a weight type of gen_weights.
WEIGHT_FILE_TYPES = ('.npy', '.h5', '.hdf5')


# ── the options that the scripts share ───────────────────────────────────────
def add_input_arguments(parser):
    """Add the option group 'input' with the options of the sinogram file to parser.  Return the
    group, so that a script can add its own options to it."""
    group = parser.add_argument_group('input')
    group.add_argument('--sino', required=True, help='sinogram file: .npy (memory mapped) or .h5/.hdf5')
    group.add_argument('--dataset', help='dataset name inside an HDF5 sinogram (default: the only one)')
    return group


def add_angle_arguments(group, default_span):
    """Add the two options that give the view angles to group.  default_span is the default of
    --angle-span in degrees."""
    group.add_argument('--angles', help='.npy file of view angles in radians, one per view')
    group.add_argument('--angle-span', type=float, default=default_span,
                       help='without --angles: equally spaced views over this many degrees (default %(default)s)')


def add_output_arguments(parser, part_name):
    """Add the option group 'output' with the options of the output file to parser.  part_name
    is the name of a part in the help texts, 'band' or 'slab'.  Return the group."""
    group = parser.add_argument_group('output')
    group.add_argument('--output', required=True, help='reconstruction file: .h5 (export_recon_hdf5 layout) or .npy')
    group.add_argument('--resume', action='store_true',
                       help='continue an interrupted run from its progress file')
    group.add_argument('--max-parts', type=int, help=f'stop after this many {part_name}s (for testing resume)')
    return group


def add_device_arguments(parser, part_name):
    """Add the option group 'devices and memory' to parser.  part_name is the name of a part in
    the help texts, 'band' or 'slab'.  Return the group."""
    group = parser.add_argument_group('devices and memory')
    group.add_argument('--num-gpus', type=int, help='pin the GPU count (default: the package chooses)')
    group.add_argument('--devices', help=f"explicit device list for every {part_name}, e.g. 'cpu' or 'cuda:0,cuda:1'")
    group.add_argument('--compile-off', action='store_true',
                       help='build the models without torch.compile, for a test on a CPU')
    group.add_argument('--slices-per-section', type=int,
                       help=f'slices per {part_name} (default: the smallest number of {part_name}s that the '
                            'memory check accepts)')
    group.add_argument('--margin', type=float, default=DEFAULT_MARGIN,
                       help=f'safety margin of the memory check of each {part_name}: a {part_name} fits when '
                            '(1 + margin) x its estimated peak is at most the free GPU memory (default '
                            '%(default)s; the package uses 0.15)')
    return group


def compile_mode(args):
    """Return the compile_mode of the models that the option --compile-off asks for."""
    return 'off' if args.compile_off else 'auto'


def apply_device_options(model, args):
    """Apply the options --num-gpus, --devices, and --margin to model, which is the model of the
    whole scan.  Every part model takes these settings from model."""
    if args.num_gpus is not None:
        os.environ['MBIRTORCH_NUM_DEVICES'] = str(args.num_gpus)
    if args.devices:
        model.configure_devices(devices=args.devices.split(','))
    model.memory_check_margin = args.margin


def view_angles(args, num_views):
    """Return the angles of the views in radians, from the file of --angles or from --angle-span."""
    if args.angles:
        angles = np.load(args.angles).astype(np.float32).reshape(-1)
        if angles.shape[0] != num_views:
            raise SystemExit(f'{args.angles} holds {angles.shape[0]} angles for {num_views} views')
        return angles
    return np.linspace(0, np.deg2rad(args.angle_span), num_views, endpoint=False, dtype=np.float32)


def read_sinogram_shape(path, dataset=None):
    """Return the shape of the sinogram in the file at path."""
    source = SinogramSource(path, dataset)
    source.close()
    return source.shape


def print_sizes(sinogram_shape, recon_shape):
    """Print the shapes of the sinogram and of the volume, and their sizes in GB."""
    print(f'sinogram {tuple(sinogram_shape)} ({math.prod(sinogram_shape) * FLOAT_BYTES / GB:.1f} GB), '
          f'volume {tuple(recon_shape)} ({math.prod(recon_shape) * FLOAT_BYTES / GB:.1f} GB)', flush=True)


# ── the sinogram on disk ─────────────────────────────────────────────────────
def read_exact(fd, view, offset):
    """Fill the memoryview view with the bytes at offset of the file fd."""
    done = 0
    while done < len(view):
        count = os.preadv(fd, [view[done:]], offset + done)
        if count == 0:
            raise EOFError(f'the file ends before offset {offset + done}')
        done += count


def band_pieces(shape, lo, hi, buffer, start=0):
    """Return one (file offset, memoryview) pair for each view of the detector rows [lo, hi).

    shape is the shape (views, rows, channels) of a float32 sinogram in a file, and start is the
    file offset of its first value.  buffer is the contiguous array that holds the rows."""
    num_views, num_rows, num_channels = shape
    flat = memoryview(buffer).cast('B')
    band_bytes = (hi - lo) * num_channels * FLOAT_BYTES
    return [(start + (view * num_rows + lo) * num_channels * FLOAT_BYTES,
             flat[view * band_bytes:(view + 1) * band_bytes]) for view in range(num_views)]


class SinogramSource:
    """Reads bands of detector rows from a sinogram file without loading the file.

    io_threads threads read a float32 .npy file.  They are much faster than a memory map on a
    parallel file system, where each page fault waits for a small read."""

    def __init__(self, path, dataset=None, io_threads=DEFAULT_IO_THREADS):
        self.path = path
        ext = os.path.splitext(path)[1].lower()
        self._file = self._fd = None
        if ext == '.npy':
            self.array = np.load(path, mmap_mode='r')
        elif ext in ('.h5', '.hdf5'):
            import h5py
            self._file = h5py.File(path, 'r')
            names = list(self._file.keys())
            if dataset is None:
                if len(names) != 1:
                    raise ValueError(f'{path} holds datasets {names}; name one with --dataset')
                dataset = names[0]
            self.array = self._file[dataset]
        else:
            raise ValueError(f'unrecognized sinogram file type {ext!r}; use .npy or .h5')
        if self.array.ndim != 3:
            raise ValueError(f'the sinogram must be 3D (views, rows, channels); got {self.array.shape}')
        self.shape = tuple(int(s) for s in self.array.shape)
        if ext == '.npy' and self.array.dtype == np.float32 and self.array.flags.c_contiguous:
            self._fd = os.open(path, os.O_RDONLY)
            self._pool = ThreadPoolExecutor(max_workers=io_threads)

    def read_rows(self, lo, hi):
        """The rows [lo, hi) as a contiguous float32 array (views, hi - lo, channels)."""
        if self._fd is None:
            return np.ascontiguousarray(self.array[:, lo:hi, :], dtype=np.float32)
        band = np.empty((self.shape[0], hi - lo, self.shape[2]), dtype=np.float32)
        self._read_pieces(band_pieces(self.shape, lo, hi, band, start=self.array.offset))
        return band

    def _read_pieces(self, pieces):
        """Fill the memoryview of each (file offset, memoryview) pair with the bytes at its offset."""
        list(self._pool.map(lambda piece: read_exact(self._fd, piece[1], piece[0]), pieces))

    def view_subsample(self, max_views=20):
        """About ``max_views`` equally spaced views, as a host array, for the
        regularization statistics.  The stride is the one subsample_views uses."""
        step = max(1, self.shape[0] // max_views)
        if self._fd is None:
            return np.ascontiguousarray(self.array[::step], dtype=np.float32)
        views = range(0, self.shape[0], step)
        sample = np.empty((len(views),) + self.shape[1:], dtype=np.float32)
        view_bytes = math.prod(self.shape[1:]) * FLOAT_BYTES
        self._read_pieces([(self.array.offset + view * view_bytes, memoryview(block).cast('B'))
                           for view, block in zip(views, sample)])
        return sample

    def close(self):
        if self._file is not None:
            self._file.close()
        if self._fd is not None:
            self._pool.shutdown()
            os.close(self._fd)


def open_sinogram(path, dataset, model, io_threads=DEFAULT_IO_THREADS):
    """Return the SinogramSource of the file at path.  The function stops if the shape of the
    sinogram differs from the sinogram shape of model."""
    source = SinogramSource(path, dataset, io_threads)
    expected = tuple(int(s) for s in model.get_params('sinogram_shape'))
    if source.shape != expected:
        source.close()
        raise SystemExit(f'{path} holds a sinogram of shape {source.shape}; the model expects {expected}')
    return source


# ── the weights and the regularization of the MBIR scripts ───────────────────
def open_weights(weights, model, io_threads=DEFAULT_IO_THREADS):
    """Return the SinogramSource of the weights if weights names a file, and None otherwise."""
    if weights is None or os.path.splitext(weights)[1].lower() not in WEIGHT_FILE_TYPES:
        return None
    return open_sinogram(weights, None, model, io_threads)


def band_weights(weights, weights_source, sino_band, row_lo, row_hi):
    """Return the weights of the detector rows [row_lo, row_hi), whose sinogram is sino_band.

    weights is None, a weight type of gen_weights, or the name of a file of weights.
    weights_source is the SinogramSource of that file, or None.  The function returns None if
    weights is None."""
    if weights_source is not None:
        return weights_source.read_rows(row_lo, row_hi)
    if weights is not None:
        return mbirtorch.gen_weights(sino_band, weight_type=weights)
    return None


def set_regularization(model, source, weights, weights_source):
    """Set the regularization parameters of model as recon sets them, and return them.

    The statistics come from the view subsample that recon would take of the sinogram file of
    source, with the weights of those views.  No data of the size of the model is placed on a
    device.  weights and weights_source are as in band_weights."""
    sample = source.view_subsample()
    if weights_source is not None:
        sample_weights = weights_source.view_subsample()
    elif weights is not None:
        sample_weights = mbirtorch.gen_weights(sample, weight_type=weights)
    else:
        sample_weights = None
    return model.auto_set_regularization_params(sample, weights=sample_weights)


# ── the volume on disk ───────────────────────────────────────────────────────
class VolumeSink:
    """Writes and reads bands of slices of the output volume.

    An ``.h5`` path is the layout of export_recon_hdf5, dataset 'recon' with axes
    (slice, col, row), one chunk per slice so that an unfinished run has written only the
    chunks it finished.  A ``.npy`` path is a memory mapped array with axes
    (slice, row, col).  Bands arrive and leave in the library's (row, col, slice) order."""

    def __init__(self, path, recon_shape, resume):
        self.path = path
        self.num_rows, self.num_cols, self.num_slices = (int(s) for s in recon_shape)
        self.is_hdf5 = os.path.splitext(path)[1].lower() != '.npy'
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        if self.is_hdf5:
            import h5py
            if resume:
                self._file = h5py.File(path, 'r+')
                self.dset = self._file['recon']
                if self.dset.shape != (self.num_slices, self.num_cols, self.num_rows):
                    raise ValueError(f'{path} holds a volume of shape {self.dset.shape}, not '
                                     f'{(self.num_slices, self.num_cols, self.num_rows)}')
            else:
                self._file = h5py.File(path, 'w')
                self.dset = self._file.create_dataset(
                    'recon', shape=(self.num_slices, self.num_cols, self.num_rows),
                    dtype=np.float32, chunks=(1, self.num_cols, self.num_rows))
                # The new file is flushed at once, so that it can be opened again if the process
                # is killed during the first part.
                self._file.flush()
            # (row, col, slice) -> (slice, col, row) is its own inverse.
            self._to_file, self._from_file = (2, 1, 0), (2, 1, 0)
        else:
            shape = (self.num_slices, self.num_rows, self.num_cols)
            if resume:
                self.dset = np.load(path, mmap_mode='r+')
                if self.dset.shape != shape:
                    raise ValueError(f'{path} holds a volume of shape {self.dset.shape}, not {shape}')
            else:
                self.dset = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
            # (row, col, slice) -> (slice, row, col), and back.
            self._to_file, self._from_file = (2, 0, 1), (1, 2, 0)

    def write(self, band, z0):
        """Write ``band`` (rows, cols, n) to slices [z0, z0 + n), one slab at a time."""
        n = band.shape[2]
        for a in range(0, n, WRITE_SLAB):
            b = min(a + WRITE_SLAB, n)
            self.dset[z0 + a:z0 + b] = np.ascontiguousarray(
                np.transpose(band[:, :, a:b], self._to_file))

    def read(self, z0, z1):
        """The slices [z0, z1) as an array (rows, cols, z1 - z0)."""
        block = np.asarray(self.dset[z0:z1])
        return np.ascontiguousarray(np.transpose(block, self._from_file))

    def set_attributes(self, attributes):
        if self.is_hdf5:
            for key, value in attributes.items():
                self.dset.attrs[key] = value

    def flush(self):
        """Write the buffered data to disk.  If the process is killed before the next write, the
        file can be opened again, and it holds all data written so far."""
        (self._file if self.is_hdf5 else self.dset).flush()

    def close(self):
        if self.is_hdf5:
            self._file.close()
        else:
            self.dset.flush()


def write_recon_attributes(sink, recon_dict):
    """Write the attributes of an export_recon_hdf5 file to an HDF5 output.  An attribute that
    the HDF5 library refuses, for example because it is too large, is reported and left out."""
    for key, value in _recon_attributes(recon_dict, VOLUME_NDIM).items():
        try:
            sink.set_attributes({key: value})
        except (OSError, RuntimeError) as error:
            print(f'the attribute {key!r} was not written: {error}')


# ── the progress file ────────────────────────────────────────────────────────
def save_json(path, record):
    """Write record to path.  The folder of path is created if it does not exist.  The file at
    path is replaced in one step, so a process that is killed during the write leaves either the
    old file or the new file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(record, f, indent=1)
    os.replace(path + '.tmp', path)


def model_settings(model):
    """Return the parameters of model in a form that a JSON file holds.  An array parameter, such
    as the angles, is replaced by the SHA-256 hash of its bytes.  The progress file records these
    settings, so that --resume can refuse to continue a run of another model."""
    required, optional, regularization = model.get_all_params()
    settings = {}
    for name, value in {**required, **optional, **regularization}.items():
        if name in UNRECORDED_PARAMS:
            continue
        if isinstance(value, np.ndarray):
            value = 'sha256 ' + hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        elif isinstance(value, np.generic):
            value = value.item()
        settings[name] = value
    return settings


class ProgressFile:
    """The record of a run, in a JSON file beside the output file.

    The file holds the settings of the run and one entry for each finished part.  With resume,
    the object reads the file of the interrupted run, and the run continues after the parts
    that this file records.  part_name is the name of a part in the messages, 'band' or
    'slab'."""

    def __init__(self, output_path, part_name, resume):
        self.path = os.path.splitext(output_path)[0] + '_progress.json'
        self.part_name, self.resume = part_name, resume
        self.config, self.done = None, []
        self._interrupted = None
        if resume:
            if not os.path.exists(self.path):
                raise SystemExit(f'--resume needs {self.path}, which does not exist')
            with open(self.path) as f:
                self._interrupted = json.load(f)

    def num_parts(self, given, choose):
        """Return the number of parts of the run.  A resumed run keeps the number of the
        interrupted run.  A new run takes given, or the result of choose() if given is None."""
        if self.resume:
            num_parts = self._interrupted['config']['num_parts']
            if given is not None and given != num_parts:
                raise SystemExit(f'{self.path} was written by a run with {num_parts} {self.part_name}(s)')
            return num_parts
        return given if given is not None else choose()

    def start(self, config):
        """Begin the run with the settings config, which must hold 'num_parts'.  A new run
        replaces the file of an earlier run.  A resumed run must have the settings of the
        interrupted run, and it takes over the finished parts of that run."""
        # The settings are compared in the form that the file holds.
        self.config = json.loads(json.dumps(config))
        if not self.resume:
            self._save()
            return
        if self._interrupted['config'] != self.config:
            raise SystemExit(f'{self.path} was written by a run with different settings')
        self.done = self._interrupted['parts']
        if [entry['index'] for entry in self.done] != list(range(len(self.done))):
            raise SystemExit(f'{self.path} has {self.part_name}s out of order; start over')
        print(f'resuming after {len(self.done)} finished {self.part_name}(s)', flush=True)

    def record(self, entry):
        """Add the entry of a finished part to the file.  Call this function only after the
        output file is flushed."""
        self.done.append(entry)
        self._save()

    @property
    def finished(self):
        """True if the file records every part of the run."""
        return len(self.done) == self.config['num_parts']

    def _save(self):
        save_json(self.path, {'config': self.config, 'parts': self.done})


def open_output(path, recon_shape, progress, config):
    """Begin the run of progress with the settings config, then open the output file at path.
    Return the VolumeSink of the output file.  A new run replaces the progress file of an earlier
    run before it creates the output file.  --resume then cannot skip parts that the new output
    file does not hold."""
    progress.start(config)
    return VolumeSink(path, recon_shape, resume=progress.resume)


# ── the number of parts ──────────────────────────────────────────────────────
def num_parts_for(slices_per_section, num_slices):
    """Return the number of parts of at most slices_per_section slices each, or None if
    slices_per_section is None."""
    if slices_per_section is None:
        return None
    if slices_per_section < 1:
        raise SystemExit('--slices-per-section must be at least 1')
    return -(-num_slices // slices_per_section)


def largest_parts(plan):
    """Return the parts of plan that need the most memory.  A part is left out if another part
    has at least as many slices and at least as many detector rows.  A part with no detector row
    is left out too."""
    sizes = {(slice_hi - slice_lo, row_hi - row_lo): (slice_lo, slice_hi, row_lo, row_hi)
             for slice_lo, slice_hi, row_lo, row_hi in plan if row_hi > row_lo}
    return [part for size, part in sizes.items()
            if not any(other != size and other[0] >= size[0] and other[1] >= size[1] for other in sizes)]


def smallest_fitting_count(fits, max_count):
    """Return the smallest number of parts, from 1 to max_count, for which fits(count) is true.
    Return None if no number fits.  fits(count) must be true for every number above the first
    number that fits, as it is when more parts are smaller parts.  The function tests max_count
    first, so that it ends at once if no number fits."""
    if not fits(max_count):
        return None
    for count in range(1, max_count):
        if fits(count):
            return count
    return max_count


def choose_num_parts(model, plan_of, part_model_of, max_count, part_name, workload, **call_arrays):
    """Return the smallest number of parts, from 1 to max_count, for which the memory check of the
    package accepts every part.  Use this function when the user gave no size of a part.

    model is the model of the whole scan, and its devices must be GPUs.  plan_of(count) returns the
    plan of count parts.  part_model_of(slice_lo, slice_hi, row_lo, row_hi) returns the model of a
    part.  workload and call_arrays are the arguments of the memory check."""
    if any(device.type != 'cuda' for device in model.sino_placement.devices):
        raise SystemExit('the memory check has no limit for a device that is not a GPU; give --slices-per-section')

    def fits(count):
        return all(part_model_of(*part)._fits_available_devices(workload=workload, **call_arrays)
                   for part in largest_parts(plan_of(count)))

    num_parts = smallest_fitting_count(fits, max_count)
    if num_parts is None:
        raise SystemExit(f'no number of {part_name}s up to {max_count} fits the GPUs at margin '
                         f'{model.memory_check_margin}')
    return num_parts


def print_plan(plan, part_name, num_rows):
    """Print the number of parts of plan, their largest number of slices, and the largest number
    of detector rows that a part reads."""
    largest_slices = max(slice_hi - slice_lo for slice_lo, slice_hi, _row_lo, _row_hi in plan)
    largest_rows = max(row_hi - row_lo for _slice_lo, _slice_hi, row_lo, row_hi in plan)
    print(f'{len(plan)} {part_name}(s) of up to {largest_slices} slices; the largest {part_name} reads '
          f'{largest_rows} of {num_rows} detector rows', flush=True)


# ── the run ──────────────────────────────────────────────────────────────────
def peak_host_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def gpu_count():
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def start_gpu_peaks():
    """Release the unused GPU memory and restart the peak counters.  The peaks of a part then do
    not include memory that an earlier part reserved."""
    for index in range(gpu_count()):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(index)


def gpu_peaks():
    """Return two lists with one value in GiB for each GPU: the peak memory that torch allocated
    since start_gpu_peaks, and the peak memory that torch reserved."""
    return ([round(torch.cuda.max_memory_allocated(index) / GiB, 2) for index in range(gpu_count())],
            [round(torch.cuda.max_memory_reserved(index) / GiB, 2) for index in range(gpu_count())])


def run_parts(plan, read, reconstruct, sink, progress, max_parts=None, write=None):
    """Reconstruct the parts of plan that progress does not record, in order.

    plan holds one (slice_lo, slice_hi, row_lo, row_hi) tuple for each part.  The slices are
    those that the part gives to the volume, and the rows are the detector rows that its
    reconstruction reads.  For part k, the function calls data = read(k), then
    part, values = reconstruct(k, data), then write(k, part).  part is an array (rows, cols,
    slices), and values is a dict that is recorded with the part.  Without write, the function
    writes part to the slices of the plan.

    After the write, the function flushes the output file, and only then it records the part in
    the progress file.  A process that is killed at any time then leaves a progress file that
    records only parts that the output file holds.

    The function stops before the part of index max_parts if max_parts is not None."""
    name, num_parts = progress.part_name, len(plan)
    for k, (slice_lo, slice_hi, row_lo, row_hi) in enumerate(plan):
        if k < len(progress.done):
            continue
        if max_parts is not None and k >= max_parts:
            print(f'stopping after {k} {name}(s) as asked; resume with --resume', flush=True)
            break
        rows = f'detector rows {row_lo}-{row_hi - 1}' if row_hi > row_lo else 'no detector rows'
        print(f'\n=== {name} {k + 1} of {num_parts}: slices {slice_lo}-{slice_hi - 1}, {rows} ===', flush=True)
        t_part = time.time()
        data = read(k)
        t_read = time.time() - t_part
        start_gpu_peaks()
        part, values = reconstruct(k, data)
        gpu_peak, gpu_reserved_peak = gpu_peaks()
        del data
        t_recon = time.time() - t_part - t_read
        if write is None:
            sink.write(part, slice_lo)
        else:
            write(k, part)
        del part
        sink.flush()
        t_write = time.time() - t_part - t_read - t_recon

        entry = {'index': k, 'slices': [slice_lo, slice_hi], 'rows': [row_lo, row_hi], **values,
                 'gpu_peak_GiB': gpu_peak, 'gpu_reserved_peak_GiB': gpu_reserved_peak,
                 'read_s': round(t_read, 1), 'recon_s': round(t_recon, 1), 'write_s': round(t_write, 1),
                 'peak_host_rss_GB': round(peak_host_bytes() / GB, 1)}
        progress.record(entry)
        recorded = ''.join(f', {key} {value}' for key, value in values.items())
        print(f'{name} {k + 1} done: read {t_read:.0f} s, recon {t_recon:.0f} s, write {t_write:.0f} s{recorded}; '
              f'peak host RSS {entry["peak_host_rss_GB"]:.0f} GB', flush=True)


def finish_output(sink, progress, model, recon_params):
    """Close the output file.  If every part is finished, first write the attributes of an
    export_recon_hdf5 file to an HDF5 output.  The attributes hold the parameters of model, which
    is the model of the whole scan, and the dict recon_params."""
    if progress.finished and sink.is_hdf5:
        write_recon_attributes(sink, model.get_recon_dict(recon_params=recon_params, save_log=False))
    sink.close()


def print_summary(progress, seconds, output_path):
    """Print whether the run is finished, the seconds of this run, and for each GPU the largest
    peaks of a part."""
    done, name = progress.done, progress.part_name
    print(f'\n{"finished" if progress.finished else "stopped"}: {len(done)} of {progress.config["num_parts"]} '
          f'{name}(s), {seconds:.0f} s this run, peak host RSS {peak_host_bytes() / GB:.0f} GB; output {output_path}')
    for index in range(gpu_count()):
        # A part that an earlier process recorded can have values for fewer GPUs.
        allocated = max((entry['gpu_peak_GiB'][index] for entry in done
                         if index < len(entry['gpu_peak_GiB'])), default=0.0)
        reserved = max((entry['gpu_reserved_peak_GiB'][index] for entry in done
                        if index < len(entry['gpu_reserved_peak_GiB'])), default=0.0)
        total_memory = torch.cuda.get_device_properties(index).total_memory
        print(f'  GPU {index}: largest peak of a {name} {allocated:.1f} GiB allocated, {reserved:.1f} GiB reserved '
              f'of {total_memory / GiB:.1f} GiB')


# ── the direct reconstruction by parts ───────────────────────────────────────
def recon_direct_on_disk(model, sino_file, output_file, plan_of, part_model_of, part_name, method,
                         filter_name='ramp', slices_per_section=None, dataset=None, resume=False, max_parts=None):
    """Reconstruct the scan of model by its direct method, one part at a time, from sino_file to
    output_file.  A script of this folder calls this function with the two functions of its
    geometry.

    Every part is reconstructed with recon_direct of its own model from the detector rows that the
    part reads.  plan_of(count) returns the plan of count parts, as run_parts takes it.
    part_model_of(slice_lo, slice_hi, row_lo, row_hi) returns the model of a part.  The result
    equals recon_direct of the whole scan if the rows of each part hold every row that its voxels
    touch.

    model is the model of the whole scan.  Its devices and the margin of its memory check apply
    to every part.  part_name is the name of a part in the messages.  method is the name of the
    method in the attributes of an HDF5 output.  slices_per_section sets the largest number of
    slices of a part.  If it is None, the function takes the smallest number of parts that the
    memory check accepts.  With resume, the function continues the interrupted run of
    output_file.  The function stops before the part of index max_parts if max_parts is not
    None."""
    t_start = time.time()
    source = open_sinogram(sino_file, dataset, model)
    recon_shape = tuple(int(s) for s in model.get_params('recon_shape'))
    num_slices = recon_shape[2]
    print_sizes(source.shape, recon_shape)

    progress = ProgressFile(output_file, part_name, resume)
    num_parts = progress.num_parts(
        num_parts_for(slices_per_section, num_slices),
        lambda: choose_num_parts(model, plan_of, part_model_of, num_slices, part_name, workload='direct'))
    if not 1 <= num_parts <= num_slices:
        raise SystemExit(f'the number of {part_name}s must be between 1 and the number of slices, {num_slices}')
    plan = plan_of(num_parts)
    print_plan(plan, part_name, source.shape[1])
    config = {'num_parts': num_parts, 'filter_name': filter_name, 'model_params': model_settings(model)}
    sink = open_output(output_file, recon_shape, progress, config)

    def read(k):
        """Return the detector rows of part k, or None if the part reads no row."""
        _slice_lo, _slice_hi, row_lo, row_hi = plan[k]
        return source.read_rows(row_lo, row_hi) if row_hi > row_lo else None

    def reconstruct(k, rows):
        """Return the direct reconstruction of part k from its detector rows.  The function
        records no value of its own for a part."""
        slice_lo, slice_hi, _row_lo, _row_hi = plan[k]
        if rows is None:
            # No detector row measures this part, so its back projection is zero.
            return np.zeros(recon_shape[:2] + (slice_hi - slice_lo,), dtype=np.float32), {}
        return part_model_of(*plan[k]).recon_direct(rows, filter_name=filter_name), {}

    run_parts(plan, read, reconstruct, sink, progress, max_parts)

    finish_output(sink, progress, model, {'method': method, 'num_parts': num_parts, 'filter_name': filter_name})
    source.close()
    print_summary(progress, time.time() - t_start, output_file)
