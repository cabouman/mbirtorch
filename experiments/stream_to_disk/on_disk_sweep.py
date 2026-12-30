"""The exact slab sweep, which the two sweep scripts of this folder share.

The sweep reconstructs a scan by MBIR, and it converges to the result of ``recon``.  It keeps four
arrays outside the GPU for the whole run: the volume, the error sinogram, the weights, and the
diagonal of the Hessian of the data term.  The error sinogram is the sinogram minus the projection
of the volume.  The arrays stay in host memory, or in files of a work folder.

The volume is divided into slabs of slices, and the detector rows that measure a slab are its
band.  In each iteration the sweep visits the slabs in order along the axis.  A visit copies the
slab, its part of the Hessian diagonal, and its band of the error sinogram and of the weights to
the GPU.  It runs one iteration of the solver of ``recon`` on the slab.  In the prior, the slice
next to each end of the slab keeps its value.  The visit then copies the slab and its band of the
error sinogram back.

Only the rows of its band measure a slab.  Each visit therefore lowers the cost function of
``recon``, and the error sinogram stays equal to the sinogram minus the projection of the volume.
The sweeps converge to the result of ``recon``.  In cone beam, thin slabs need more iterations
than ``recon``, because a ray crosses the slices of several slabs.

On the GPU, a visit stores its bands of the error sinogram and of the weights in the order of the
projection kernels, which ``mbirtorch.projectors.KernelOrder`` describes.  This module calls it the
kernel order.  The solver then uses the bands without a copy, and no projection copies a sinogram.
The visit stores the bands in the usual order (view, detector row, channel) if the projections do
not accept the kernel order, or if the slab fits on the GPU only in the usual order.

The start is the start of ``recon``: the direct reconstruction, scaled to fit the sinogram.  The
sweep computes it one slab at a time.  The sweep stops when the relative change of the volume in
one iteration is below a threshold, as ``recon`` stops, or after a given number of iterations.

With a work folder, the sweep reads the next slab and writes the last slab while the GPU computes.
A visit releases the host copy of its slab as soon as the slab is on the GPU, and only then starts
the read of the next slab.  The host then holds the data of one slab and the new slab and band of
one visit at one time.

The record of a run holds, for each iteration, the change of the volume, the weighted squared
error of the error sinogram, the time, the peak memory of the GPU and of the host, and the time
that the reads and writes of the work files took.  It also holds the time of each step of each
visit, and it tells whether the solver used the kernel order.

The fixed slices enter through the halo arguments of the qGGMRF prior of the package, which the
multi-GPU path uses for the boundary slices of a device.  This module replaces
``mbirtorch._sharding.exchange_qggmrf_halos`` during each visit, so that a model on one device
receives the fixed slices.  For this reason, every visit runs on one device.  The module also
calls the private method ``TomographyModel._vcd_recon``, which runs the iterations of ``recon``.
"""

import collections
import functools
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

# on_disk_common sets the allocator option of torch, so this import comes before that of torch.
from on_disk_common import (
    FLOAT_BYTES, GB, GiB, VolumeSink, band_weights, choose_num_parts, gpu_peaks, largest_parts, model_settings,
    num_parts_for, open_sinogram, open_weights, peak_host_bytes, print_plan, print_sizes, save_json,
    set_regularization, smallest_fitting_count, start_gpu_peaks, write_recon_attributes)

import numpy as np
import torch

from mbirtorch import _sharding, vcd_utils
from mbirtorch._memory_estimate import image_l1_norm

# The disk test on gilbreth scratch moved 0.82 GiB/s with 8 threads and 0.65 GiB/s with 1 thread.
DEFAULT_IO_THREADS = 8
# A read or write of a block of slices is divided into pieces of this many bytes, one for each
# thread of the pool.
IO_PIECE_BYTES = 64 * 1024 ** 2
# A copy between host memory and the GPU is divided into pieces of about this many bytes.
COPY_PIECE_BYTES = 256 * 1024 ** 2
# The initialization reads this many detector rows of the sinogram at one time.
INIT_ROW_BLOCK = 16
# The arrays of the store.  x is the volume, h the Hessian diagonal, e the error sinogram, and w
# the weights.
VOLUME_NAMES = ('x', 'h')
SINOGRAM_NAMES = ('e', 'w')
# The default settings of recon.
DEFAULT_MAX_ITERATIONS = 15
DEFAULT_STOP_PCT = 0.2
# Writing this value to /proc/self/clear_refs sets the peak resident memory of the process to its
# present value (Linux 4.0 and later).
CLEAR_PEAK_RSS = '5'
# The sum of the weighted squared error runs over groups of this many views, so that its double
# precision copy needs little GPU memory.
ERROR_SUM_VIEWS = 64


# ── the options of the sweep scripts ─────────────────────────────────────────
def add_sweep_arguments(parser):
    """Add the option groups 'output' and 'reconstruction' of the sweep scripts to parser."""
    out = parser.add_argument_group('output')
    out.add_argument('--output', required=True, help='reconstruction file: .h5 (export_recon_hdf5 layout) or .npy')
    out.add_argument('--work-dir',
                     help='folder for the files of the volume, the error sinogram, the weights, and the Hessian '
                          'diagonal (default: hold them in host memory)')
    out.add_argument('--io-threads', type=int, default=DEFAULT_IO_THREADS,
                     help='threads that read and write the files of --work-dir (default %(default)s)')
    rec = parser.add_argument_group('reconstruction')
    rec.add_argument('--weights', default='none',
                     help="'none' (default), 'transmission', 'transmission_root', or a .npy or .h5 file")
    rec.add_argument('--max-iterations', type=int, default=DEFAULT_MAX_ITERATIONS)
    rec.add_argument('--stop-pct', type=float, default=DEFAULT_STOP_PCT,
                     help='stop when the relative change of the volume in one iteration is below this percent '
                          '(default %(default)s; 0 runs exactly max-iterations)')
    rec.add_argument('--sharpness', type=float, default=1.0)
    rec.add_argument('--snr-db', type=float, default=30.0)
    rec.add_argument('--positivity', action='store_true')
    rec.add_argument('--seed', type=int, help='seed of the pixel partitions and of the order of their subsets')


def check_one_device(args):
    """Stop if the device options ask for more than one device."""
    if (args.num_gpus is not None and args.num_gpus > 1) or (args.devices and len(args.devices.split(',')) > 1):
        raise SystemExit('the sweep runs each slab on one device; give one device')


def apply_model_options(model, args):
    """Apply the options --sharpness, --snr-db, and --positivity to model."""
    model.set_params(sharpness=args.sharpness, snr_db=args.snr_db, positivity_flag=args.positivity, verbose=1,
                     no_warning=True)


def sweep_keywords(args):
    """Return the keyword arguments of recon_sweep_on_disk that the options give."""
    return {'weights': None if args.weights == 'none' else args.weights, 'max_iterations': args.max_iterations,
            'stop_threshold_change_pct': args.stop_pct, 'slices_per_section': args.slices_per_section,
            'work_dir': args.work_dir, 'io_threads': args.io_threads, 'dataset': args.dataset, 'seed': args.seed}


# ── the four arrays of the sweep ─────────────────────────────────────────────
def _read_exact(fd, view, offset):
    """Read len(view) bytes at offset of the file fd into the memoryview view."""
    done = 0
    while done < len(view):
        count = os.preadv(fd, [view[done:]], offset + done)
        if count == 0:
            raise EOFError(f'the work file ends before offset {offset + done}')
        done += count


def _write_exact(fd, view, offset):
    """Write the bytes of the memoryview view at offset of the file fd."""
    done = 0
    while done < len(view):
        done += os.pwritev(fd, [view[done:]], offset + done)


class SlabStore:
    """Holds the volume, the Hessian diagonal, the error sinogram, and the weights of a sweep.

    The methods read_slab and write_slab move the data of one slab.  The other methods read and
    write any block of slices or band of rows, for the initialization and for the output.

    Without work_dir, the arrays are numpy arrays in host memory.  With work_dir, they are files in
    that folder, which the store reads and writes with os.preadv and os.pwritev in a pool of
    io_threads threads.  The store then runs every read and write in one background thread, in the
    order of the calls.  prefetch(k) starts the read of slab k there, so that the read runs while
    the GPU computes the slab before it.  write_slab returns at once, so that the write runs while
    the GPU computes the next slab.  A prefetched read can start before the write of the slab
    before it, so read_slab copies the parts that this write changes from the last written slab.
    If a write of a slab fails, a later read_slab or finish raises its error.  The store records
    the size and the time of each read and write of a slab in io_log.

    plan holds one (slice_lo, slice_hi, row_lo, row_hi) tuple for each slab.  A block of the
    volume has the axes (slice, row, col), so that a slab is one block of its file.  A band of the
    sinogram has the axes (view, detector row, channel)."""

    def __init__(self, plan, recon_shape, sinogram_shape, has_weights, work_dir=None,
                 io_threads=DEFAULT_IO_THREADS, file_stem='sweep'):
        num_rows, num_cols, num_slices = (int(s) for s in recon_shape)
        self.plan = plan
        self.shapes = {'x': (num_slices, num_rows, num_cols), 'h': (num_slices, num_rows, num_cols),
                       'e': tuple(int(s) for s in sinogram_shape)}
        if has_weights:
            self.shapes['w'] = self.shapes['e']
        self.in_files = work_dir is not None
        self._last = None
        self._pending = {}
        # The writes of slabs whose result the store has not checked yet.
        self._writes = collections.deque()
        # One (kind, slab, bytes, seconds) tuple for each read or write of a slab in the work files.
        self.io_log = collections.deque()
        if self.in_files:
            os.makedirs(work_dir, exist_ok=True)
            self.paths = {name: os.path.join(work_dir, f'{file_stem}_{name}.f32') for name in self.shapes}
            self.fds = {}
            for name, shape in self.shapes.items():
                fd = os.open(self.paths[name], os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
                # The new file reads as zeros.
                os.ftruncate(fd, math.prod(shape) * FLOAT_BYTES)
                self.fds[name] = fd
            self._pool = ThreadPoolExecutor(max_workers=io_threads)
            # A pool of one thread runs its tasks in the order in which they were submitted.
            self._queue = ThreadPoolExecutor(max_workers=1)
        else:
            self.arrays = {name: np.zeros(shape, dtype=np.float32) for name, shape in self.shapes.items()}

    @property
    def has_weights(self):
        return 'w' in self.shapes

    # The methods that run in the background thread.
    def _pieces(self, name, lo, hi, buffer):
        """Return the (file offset, memoryview) pairs of slices or rows [lo, hi) of the array name
        and of the contiguous buffer that holds them."""
        flat = memoryview(buffer).cast('B')
        if name in VOLUME_NAMES:
            slice_bytes = math.prod(self.shapes[name][1:]) * FLOAT_BYTES
            total = (hi - lo) * slice_bytes
            return [(lo * slice_bytes + a, flat[a:min(a + IO_PIECE_BYTES, total)])
                    for a in range(0, total, IO_PIECE_BYTES)]
        num_views, num_rows, num_channels = self.shapes[name]
        band_bytes = (hi - lo) * num_channels * FLOAT_BYTES
        return [((view * num_rows + lo) * num_channels * FLOAT_BYTES, flat[view * band_bytes:(view + 1) * band_bytes])
                for view in range(num_views)]

    def _block_shape(self, name, lo, hi):
        shape = self.shapes[name]
        return (hi - lo,) + shape[1:] if name in VOLUME_NAMES else (shape[0], hi - lo, shape[2])

    def _read_now(self, name, lo, hi):
        if not self.in_files:
            array = self.arrays[name]
            return np.array(array[lo:hi] if name in VOLUME_NAMES else array[:, lo:hi], dtype=np.float32)
        buffer = np.empty(self._block_shape(name, lo, hi), dtype=np.float32)
        fd = self.fds[name]
        list(self._pool.map(lambda piece: _read_exact(fd, piece[1], piece[0]), self._pieces(name, lo, hi, buffer)))
        return buffer

    def _write_now(self, name, lo, block):
        block = np.ascontiguousarray(block, dtype=np.float32)
        if not self.in_files:
            if name in VOLUME_NAMES:
                self.arrays[name][lo:lo + block.shape[0]] = block
            else:
                self.arrays[name][:, lo:lo + block.shape[1]] = block
            return
        hi = lo + (block.shape[0] if name in VOLUME_NAMES else block.shape[1])
        fd = self.fds[name]
        list(self._pool.map(lambda piece: _write_exact(fd, piece[1], piece[0]), self._pieces(name, lo, hi, block)))

    def _read_slab_now(self, k):
        t_start = time.time()
        slice_lo, slice_hi, row_lo, row_hi = self.plan[k]
        num_slices = self.shapes['x'][0]
        # The slab and the slice next to each of its ends.
        first, last = max(slice_lo - 1, 0), min(slice_hi + 1, num_slices)
        block = self._read_now('x', first, last)
        data = {'x': block[slice_lo - first:slice_hi - first],
                'below': block[0] if slice_lo > 0 else None,
                'above': block[-1] if slice_hi < num_slices else None,
                'h': self._read_now('h', slice_lo, slice_hi),
                'e': self._read_now('e', row_lo, row_hi),
                'w': self._read_now('w', row_lo, row_hi) if self.has_weights else None}
        if self.in_files:
            num_bytes = block.nbytes + sum(data[name].nbytes for name in ('h', 'e', 'w') if data[name] is not None)
            self.io_log.append(('read', k, num_bytes, time.time() - t_start))
        return data

    def _write_slab_now(self, k, x_block, e_band):
        t_start = time.time()
        self._write_now('x', self.plan[k][0], x_block)
        self._write_now('e', self.plan[k][2], e_band)
        if self.in_files:
            self.io_log.append(('write', k, x_block.nbytes + e_band.nbytes, time.time() - t_start))

    def _run(self, function, *args):
        """Run function(*args) after the reads and writes that were asked for before, and return
        its result."""
        if not self.in_files:
            return function(*args)
        return self._queue.submit(function, *args).result()

    # The methods for the initialization and the output.
    def read(self, name, lo, hi):
        """Return the slices or the detector rows [lo, hi) of the array name, as a new array."""
        return self._run(self._read_now, name, lo, hi)

    def write(self, name, lo, block):
        """Write block to the array name, from slice or detector row lo on."""
        self._run(self._write_now, name, lo, block)

    # The methods of the sweep.
    def prefetch(self, k):
        """Start the read of slab k.  The call has no effect if the arrays are in host memory."""
        if self.in_files and k not in self._pending:
            self._pending[k] = self._queue.submit(self._read_slab_now, k)

    def read_slab(self, k):
        """Return the data of slab k as a dict of new arrays: the slab 'x', the slices 'below'
        and 'above' its ends (None at an end of the volume), its part 'h' of the Hessian diagonal,
        and its bands 'e' and 'w' of the error sinogram and of the weights ('w' is None without
        weights)."""
        self._raise_failed_write()
        future = self._pending.pop(k, None)
        data = future.result() if future is not None else self._run(self._read_slab_now, k)
        if self.in_files and self._last is not None:
            self._copy_last_write(k, data)
        # Every later read starts after the last write, so the last slab is no longer needed here.
        self._last = None
        return data

    def write_slab(self, k, x_block, e_band):
        """Write the slab x_block (slice, row, col) and its band e_band of the error sinogram."""
        if self.in_files:
            self._last = (k, x_block, e_band)
            self._writes.append(self._queue.submit(self._write_slab_now, k, x_block, e_band))
        else:
            self._write_slab_now(k, x_block, e_band)

    def take_io_log(self):
        """Return the reads and writes of slabs since the last call, and empty the log."""
        return [self.io_log.popleft() for _ in range(len(self.io_log))]

    def _copy_last_write(self, k, data):
        """Copy into the data of slab k the values of the last written slab that overlap it."""
        last_k, x_last, e_last = self._last
        a, b, ra, rb = self.plan[last_k]
        slice_lo, slice_hi, row_lo, row_hi = self.plan[k]
        lo, hi = max(slice_lo, a), min(slice_hi, b)
        if lo < hi:
            data['x'][lo - slice_lo:hi - slice_lo] = x_last[lo - a:hi - a]
        if data['below'] is not None and a <= slice_lo - 1 < b:
            data['below'][...] = x_last[slice_lo - 1 - a]
        if data['above'] is not None and a <= slice_hi < b:
            data['above'][...] = x_last[slice_hi - a]
        lo, hi = max(row_lo, ra), min(row_hi, rb)
        if lo < hi:
            data['e'][:, lo - row_lo:hi - row_lo] = e_last[:, lo - ra:hi - ra]

    def _raise_failed_write(self):
        """Raise the error of a finished write of a slab that failed."""
        while self._writes and self._writes[0].done():
            self._writes.popleft().result()

    def _wait(self):
        """Wait for every read and write, drop the prefetched reads, and force the files to the
        storage."""
        if self.in_files:
            self._run(lambda: None)
            self._pending.clear()
            for fd in self.fds.values():
                os.fsync(fd)

    def finish(self):
        """Wait for every read and write, drop the prefetched reads, and force the files to the
        storage.  Raise the error of a write of a slab that failed."""
        self._wait()
        self._raise_failed_write()

    def close(self, remove=True):
        """Close the files, and remove them unless remove is False."""
        if not self.in_files:
            self.arrays.clear()
            return
        self._wait()
        self._queue.shutdown()
        self._pool.shutdown()
        for name, fd in self.fds.items():
            os.close(fd)
            if remove:
                os.remove(self.paths[name])


# ── one visit on the GPU ─────────────────────────────────────────────────────
class FixedSlices:
    """Within a with block, a model on one device receives below and above as the slices next to
    the two ends of its volume.  Each slice is a tensor of shape (rows * cols,) on the device of
    the model, or None at an end of the whole volume.  The prior treats None as a reflected
    boundary, as recon does at the ends of the volume."""

    def __init__(self, below, above):
        self.halos = ([below], [above])

    def __enter__(self):
        self.saved = _sharding.exchange_qggmrf_halos
        _sharding.exchange_qggmrf_halos = lambda shards, dev2dev_safe=True: self.halos
        return self

    def __exit__(self, *exc):
        _sharding.exchange_qggmrf_halos = self.saved
        return False


def _one_tensor(value):
    """Return the tensor of a container with one shard, or value itself if it is a tensor."""
    return value.tensors[0] if isinstance(value, _sharding.Shards) else value


def _synchronize(device):
    """Wait for the work that was queued on device, so that a time measurement includes it."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def copy_in_pieces(source, target):
    """Copy the tensor source to the tensor target of the same shape, one piece of the first axis
    at a time.

    Use this function for a copy between host memory and a GPU tensor that is not contiguous.
    Torch makes a temporary array on the GPU for such a copy, and the pieces keep it small."""
    step = max(1, COPY_PIECE_BYTES // (math.prod(source.shape[1:]) * source.element_size()))
    for lo in range(0, source.shape[0], step):
        target[lo:lo + step].copy_(source[lo:lo + step])


def volume_to_device(block, device):
    """Return the slices block (slice, row, col) as a tensor on device with the axes
    (row, col, slice) of the solver."""
    num_slices, num_rows, num_cols = block.shape
    volume = torch.empty((num_rows, num_cols, num_slices), dtype=torch.float32, device=device)
    copy_in_pieces(torch.from_numpy(block), volume.permute(2, 0, 1))
    return volume


def band_to_device(band, order, device):
    """Return the band (view, detector row, channel) as a tensor on device with the same axes.  If
    order is not None, the memory of the tensor is in this kernel order, with its rows of zeros."""
    if order is None:
        view = torch.empty(band.shape, dtype=torch.float32, device=device)
    else:
        stored = order.empty(band.shape[0], device)
        for rows in order.rows_of_zeros(stored):
            rows.zero_()
        view = order.usual_view(stored)
    copy_in_pieces(torch.from_numpy(band), view)
    return view


def to_host(tensor):
    """Return a copy of tensor as a contiguous numpy array."""
    array = np.empty(tuple(tensor.shape), dtype=np.float32)
    copy_in_pieces(tensor, torch.from_numpy(array))
    return array


def visit(part, data, partitions, partition_index, rng, order=None, after_copy=None, counted_rows=0):
    """Run one iteration of the solver of recon on one slab, and return a dict with the results.

    part is the model of the slab and its band.  data is the dict of SlabStore.read_slab.  The
    function empties data once the slab is on the device, so that its host arrays are released,
    and it then calls after_copy if it is given.  partitions are the pixel partitions of the run,
    and partition_index is the index of the partition of this iteration.  rng draws the order of
    the subsets.  order is the result of visit_order for the slab.  counted_rows is the number of
    rows at the start of the band whose weighted squared error the function sums.

    The dict holds the new slab 'x' (slice, row, col), its new band 'e' of the error sinogram,
    the L1 norm 'change_l1' of the change of the slab, the L1 norm 'slab_l1' of the new slab,
    the weighted squared error 'sq_error' of the counted rows, the flag 'kernel_order' that is
    True if the solver used the kernel order, and the time in seconds of the copy to the device,
    of the solver, and of the copy back."""
    device = part.torch_device

    def fixed_slice(image):
        return None if image is None else torch.from_numpy(image).to(device).reshape(-1)

    t_start = time.time()
    x, h = volume_to_device(data['x'], device), volume_to_device(data['h'], device)
    e = band_to_device(data['e'], order, device)
    w = None if data['w'] is None else band_to_device(data['w'], order, device)
    below, above = fixed_slice(data['below']), fixed_slice(data['above'])
    _synchronize(device)
    data.clear()
    if after_copy is not None:
        after_copy()
    t_copied = time.time()
    with torch.no_grad(), FixedSlices(below, above):
        old_l1 = float(image_l1_norm(x))
        sequence = np.array([partition_index])
        arrays = {'weights': w, 'init_recon': x, 'init_error_sinogram': e, 'fm_hessian': h}
        # The solver makes the same call to choose its order.
        kernel_order = part._vcd_kernel_order(partition_sequence=sequence, **arrays) is not None
        slab, stats, checkpoint = part._vcd_recon(e, partitions, sequence, 0, return_checkpoint=True, rng=rng,
                                                  **arrays)
        slab = _one_tensor(slab)
        e_band = _one_tensor(checkpoint['error_sinogram'])
        slab_l1 = float(image_l1_norm(slab))
        sq_error = weighted_sq_error(e_band, w, counted_rows)
        _synchronize(device)
        t_solved = time.time()
        # stats[2] holds the L1 norm of the change divided by the L1 norm of the new slab.  If the
        # new slab is zero, the change is the old slab.
        change_l1 = float(stats[2][0]) * slab_l1 if slab_l1 > 0 else old_l1
        x_new, e_new = to_host(slab.permute(2, 0, 1)), to_host(e_band)
    return {'x': x_new, 'e': e_new, 'change_l1': change_l1, 'slab_l1': slab_l1, 'sq_error': sq_error,
            'kernel_order': kernel_order, 'to_device_seconds': t_copied - t_start,
            'solve_seconds': t_solved - t_copied, 'to_host_seconds': time.time() - t_solved}


def weighted_sq_error(e, w, num_rows):
    """Return the sum of w e**2 over the first num_rows detector rows of the tensor e, in double
    precision.  e and w have the axes (view, detector row, channel), and w None means weights of 1."""
    total = 0.0
    for view in range(0, e.shape[0], ERROR_SUM_VIEWS):
        block = e[view:view + ERROR_SUM_VIEWS, :num_rows].double()
        square = block * block
        if w is not None:
            square *= w[view:view + ERROR_SUM_VIEWS, :num_rows]
        total += float(square.sum())
    return total


def counted_rows(plan):
    """Return, for each slab of plan, the number of rows at the start of its band that no later
    visit of an iteration changes.  Return None if the bands do not rise from slab to slab.

    The sums of the weighted squared error over these rows, taken after the visits, give the
    weighted squared error of the error sinogram at the end of an iteration.  The rows that no
    band holds are left out, because no visit changes them."""
    lows = [part[2] for part in plan]
    highs = [part[3] for part in plan]
    if any(b < a for a, b in zip(lows, lows[1:])) or any(b < a for a, b in zip(highs, highs[1:])):
        return None
    return [max(0, min(lows[k + 1], highs[k]) - lows[k]) for k in range(len(plan) - 1)] + [highs[-1] - lows[-1]]


def reset_host_peak():
    """Set the peak resident memory of this process to its present value.  The call has no effect
    on a system without /proc/self/clear_refs."""
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write(CLEAR_PEAK_RSS)
    except OSError:
        pass


def host_peak_bytes():
    """Return the peak resident memory of this process since reset_host_peak, in bytes.  On a
    system without /proc, return the peak since the start of the process."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return peak_host_bytes()


# ── the memory of a visit ────────────────────────────────────────────────────
def visit_order(part, call_arrays):
    """Return the KernelOrder in which a visit stores the bands of the slab model part on the GPU.
    Return None if the visit stores them in the usual order.

    call_arrays are the arguments of the memory check.  Call this function before the sweep places
    arrays on the GPU, because the memory check uses the free memory of the GPU."""
    return part._vcd_kernel_order(**call_arrays)


def visit_fits(part, call_arrays):
    """Return True if the memory check of the package accepts a visit of the slab model part.  The
    check uses the kernel order if the projections of part accept it."""
    if part.projector_functions.kernel_order() is None:
        return part._fits_available_devices(workload='recon', **call_arrays)
    return visit_order(part, call_arrays) is not None


def choose_num_slabs(model, plan_of, part_model_of, max_count, part_name, call_arrays):
    """Return the smallest number of slabs, from 1 to max_count, for which every visit fits on the
    GPU in the kernel order.  If no number fits in the kernel order, return the smallest number
    that fits in the usual order.  The arguments are those of choose_num_parts."""
    def fits(count):
        return all(visit_fits(part_model_of(*part), call_arrays) for part in largest_parts(plan_of(count)))

    on_gpu = all(device.type == 'cuda' for device in model.sino_placement.devices)
    num_slabs = smallest_fitting_count(fits, max_count) if on_gpu else None
    if num_slabs is None:
        num_slabs = choose_num_parts(model, plan_of, part_model_of, max_count, part_name, workload='recon',
                                     **call_arrays)
    return num_slabs


def gpu_estimates(parts, orders, call_arrays):
    """Return the GPU memory in GiB that the memory check of the package expects for each slab
    model of parts, including its margin.  Return None if the models are not on a GPU.  orders
    holds the result of visit_order for each part."""
    if parts[0].torch_device.type != 'cuda':
        return None
    peaks = [max(part._estimate_memory(kernel_order=order, **call_arrays).per_device_peaks())
             for part, order in zip(parts, orders)]
    return [round(peak * (1.0 + part.memory_check_margin) / GiB, 2) for part, peak in zip(parts, peaks)]


# ── the start of the sweep ───────────────────────────────────────────────────
def _to_numpy(array):
    array = _one_tensor(array)
    return array.detach().cpu().numpy() if torch.is_tensor(array) else np.asarray(array)


def initialize(store, plan, parts, source, weights, weights_source, row_counts):
    """Fill store with the start of recon, and return a dict with the scale factor 'alpha', the
    weighted squared error 'sq_error' of the start, and the time in seconds of each step.

    The start is the direct reconstruction of the scan, scaled by the factor alpha that fits its
    projection best to the sinogram in the weighted norm.  The store then holds this volume, its
    error sinogram, the weights, and the Hessian diagonal for the weights.  Each is computed one
    slab at a time, and the sums run in double precision.  row_counts is the list of
    counted_rows(plan), or None; the error sum runs over the rows that it counts."""
    num_rows = source.shape[1]
    counted = np.zeros(num_rows, dtype=bool)
    for (_slice_lo, _slice_hi, row_lo, _row_hi), count in zip(plan, row_counts or []):
        counted[row_lo:row_lo + count] = True
    seconds = {'direct': 0.0, 'projection': 0.0, 'hessian': 0.0}
    # The direct reconstruction of each slab, and the sum of the projections of the slabs in the
    # store of the error sinogram, which starts at zero.
    t_start = time.time()
    for k, (slice_lo, slice_hi, row_lo, row_hi) in enumerate(plan):
        part = parts[k]
        sino_band = source.read_rows(row_lo, row_hi)
        weights_band = band_weights(weights, weights_source, sino_band, row_lo, row_hi)
        if weights_band is not None:
            store.write('w', row_lo, weights_band)
        t_step = time.time()
        slab = _to_numpy(part.recon_direct(sino_band))
        seconds['direct'] += time.time() - t_step
        projection = store.read('e', row_lo, row_hi)
        t_step = time.time()
        projection += _to_numpy(part.forward_project(slab))
        seconds['projection'] += time.time() - t_step
        store.write('e', row_lo, projection)
        indices = part.full_indices_device() if part.get_params('use_ror_mask') else None
        t_step = time.time()
        hessian = _to_numpy(part.compute_hessian_diagonal(weights=weights_band, indices=indices))
        seconds['hessian'] += time.time() - t_step
        store.write('x', slice_lo, np.transpose(slab, (2, 0, 1)))
        store.write('h', slice_lo, np.transpose(hessian, (2, 0, 1)))
        del sino_band, weights_band, slab, projection, hessian
    seconds['slabs'] = time.time() - t_start

    # alpha = <w f, y> / <w f, f>, where f is the projection of the direct reconstruction.
    t_start = time.time()
    numerator, denominator = 0.0, 0.0
    for row_lo in range(0, num_rows, INIT_ROW_BLOCK):
        row_hi = min(row_lo + INIT_ROW_BLOCK, num_rows)
        y = source.read_rows(row_lo, row_hi).astype(np.float64)
        f = store.read('e', row_lo, row_hi).astype(np.float64)
        wf = f * store.read('w', row_lo, row_hi) if store.has_weights else f
        numerator += float(np.sum(wf * y))
        denominator += float(np.sum(wf * f))
    alpha = numerator / denominator if denominator > 0 else 1.0
    seconds['alpha'] = time.time() - t_start

    # The error sinogram y - alpha f, and the scaled volume.
    t_start = time.time()
    sq_error = 0.0
    for row_lo in range(0, num_rows, INIT_ROW_BLOCK):
        row_hi = min(row_lo + INIT_ROW_BLOCK, num_rows)
        f = store.read('e', row_lo, row_hi)
        error = source.read_rows(row_lo, row_hi) - np.float32(alpha) * f
        store.write('e', row_lo, error)
        rows = counted[row_lo:row_hi]
        if rows.any():
            w = store.read('w', row_lo, row_hi)[:, rows] if store.has_weights else None
            sq_error += weighted_sq_error(torch.from_numpy(np.ascontiguousarray(error[:, rows])),
                                          None if w is None else torch.from_numpy(w), int(rows.sum()))
    for slice_lo, slice_hi, _row_lo, _row_hi in plan:
        store.write('x', slice_lo, np.float32(alpha) * store.read('x', slice_lo, slice_hi))
    seconds['error_and_scale'] = time.time() - t_start
    return {'alpha': alpha, 'sq_error': sq_error if row_counts is not None else None,
            'seconds': {name: round(value, 1) for name, value in seconds.items()}}


# ── the reconstruction ───────────────────────────────────────────────────────
def prepare_model(model):
    """Put model on one device, and stop if it already has several devices.  Every slab model
    takes its devices from model."""
    if model.device_layout_is_automatic:
        model.configure_devices(1)
    elif len(model.sino_placement.devices) > 1:
        raise SystemExit('the sweep runs each slab on one device; configure the model with one device')


def recon_sweep_on_disk(model, sino_file, output_file, plan_of, part_model_of, part_name, method, weights=None,
                        max_iterations=DEFAULT_MAX_ITERATIONS, stop_threshold_change_pct=DEFAULT_STOP_PCT,
                        slices_per_section=None, work_dir=None, io_threads=DEFAULT_IO_THREADS, dataset=None,
                        seed=None, keep_work_files=False):
    """Reconstruct the scan of model by MBIR with the exact slab sweep, from sino_file to
    output_file.  A sweep script of this folder calls this function with the two functions of its
    geometry.  The function returns the record of the run, which it also writes beside the output.

    plan_of(count) returns one (slice_lo, slice_hi, row_lo, row_hi) tuple for each of count slabs,
    where the rows are the band of the slab.  The band must hold every detector row that measures
    the slab.  part_model_of(slice_lo, slice_hi, row_lo, row_hi) returns the model of a slab and
    its band.  part_name is the name of a slab in the messages, and method is the name of the
    method in the attributes of an HDF5 output.

    model is the model of the whole scan.  The function puts it on one device if its devices are
    chosen automatically.  If its auto_regularize_flag is True, the function sets its
    regularization parameters from a view subsample of the sinogram file.  weights is None, a
    weight type of gen_weights, or the name of a file of weights with the shape of the sinogram.
    max_iterations and stop_threshold_change_pct are the arguments of recon.
    slices_per_section sets the largest number of slices of a slab.  If it is None, the function
    takes the number of slabs from choose_num_slabs, which gives the thickest slabs that fit.  With
    work_dir, the volume, the error sinogram, the weights, and the Hessian diagonal are files in
    that folder, and io_threads threads read and write them.  The function removes the files at the
    end, unless keep_work_files is True.  Without work_dir, the arrays are in host memory.  dataset
    names the dataset of an HDF5 sinogram.  seed sets the generator of the pixel partitions and of
    the order of their subsets."""
    t_start = time.time()
    prepare_model(model)
    source = open_sinogram(sino_file, dataset, model)
    weights_source = open_weights(weights, model)
    recon_shape = tuple(int(s) for s in model.get_params('recon_shape'))
    num_slices = recon_shape[2]
    regularization = set_regularization(model, source, weights, weights_source)
    print_sizes(source.shape, recon_shape)
    print('regularization from the whole sinogram: '
          + ', '.join(f'{key}={value:.4g}' for key, value in regularization.items()), flush=True)

    call_arrays = {'weights': 'supplied'} if weights is not None else {}
    num_parts = num_parts_for(slices_per_section, num_slices)
    if num_parts is None:
        num_parts = choose_num_slabs(model, plan_of, part_model_of, num_slices, part_name, call_arrays)
    plan = plan_of(num_parts)
    if any(row_hi <= row_lo for _lo, _hi, row_lo, row_hi in plan):
        raise SystemExit(f'a {part_name} of {num_parts} is measured by no detector row; use fewer {part_name}s')
    print_plan(plan, part_name, source.shape[1])
    parts = []
    for part in plan:
        part_model = part_model_of(*part)
        part_model.set_params(auto_regularize_flag=False, verbose=0, no_warning=True)
        # The model of a slab prints only its warnings, and it writes no log file.
        part_model.setup_logger(logfile_path=None, print_logs=True)
        parts.append(part_model)
    orders = [visit_order(part_model, call_arrays) for part_model in parts]
    print(f'{sum(order is not None for order in orders)} of {num_parts} {part_name}(s) use the kernel order',
          flush=True)

    row_counts = counted_rows(plan)
    num_counted = None if row_counts is None else source.shape[0] * sum(row_counts) * source.shape[2]
    device = parts[0].torch_device
    record_path = os.path.splitext(output_file)[0] + '_progress.json'
    config = {'num_parts': num_parts, 'plan': [list(part) for part in plan], 'counted_rows': row_counts,
              'weights': weights, 'max_iterations': max_iterations,
              'stop_threshold_change_pct': stop_threshold_change_pct, 'seed': seed, 'work_dir': work_dir,
              'io_threads': io_threads, 'device': str(device),
              'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
              'gpu_estimate_GiB': gpu_estimates(parts, orders, call_arrays), 'margin': model.memory_check_margin,
              'stored_rows': [None if order is None else order.stored_rows for order in orders],
              'model_params': model_settings(model)}
    record = {'config': config, 'iterations': [], 'finished': False}
    save_json(record_path, record)

    def rms(sq_error):
        return None if sq_error is None else math.sqrt(sq_error / num_counted)

    stem = os.path.splitext(os.path.basename(output_file))[0]
    store = SlabStore(plan, recon_shape, source.shape, weights is not None, work_dir=work_dir,
                      io_threads=io_threads, file_stem=stem)
    try:
        t_init = time.time()
        reset_host_peak()
        start_gpu_peaks()
        start = initialize(store, plan, parts, source, weights, weights_source, row_counts)
        allocated, reserved = gpu_peaks()
        record['initialization'] = {**start, 'weighted_rms_error': rms(start['sq_error']),
                                    'total_seconds': round(time.time() - t_init, 1),
                                    'gpu_allocated_GiB': max(allocated, default=None),
                                    'gpu_reserved_GiB': max(reserved, default=None),
                                    'host_peak_GB': round(host_peak_bytes() / GB, 2)}
        save_json(record_path, record)
        print(f'start: scaled direct reconstruction, alpha {start["alpha"]:.6g}, {time.time() - t_init:.0f} s',
              flush=True)

        # recon draws the partitions first, and then the order of the subsets in each iteration.
        rng = np.random.default_rng(seed)
        granularity, sequence, use_ror_mask = model.get_params(['granularity', 'partition_sequence', 'use_ror_mask'])
        partitions = vcd_utils.gen_set_of_pixel_partitions(
            recon_shape, granularity, device=parts[0].torch_device, use_ror_mask=use_ror_mask, rng=rng)
        sequence = vcd_utils.gen_partition_sequence(sequence, max_iterations=max_iterations)

        for iteration in range(max_iterations):
            t_iteration = time.time()
            reset_host_peak()
            store.take_io_log()
            change_l1, recon_l1, sq_error, visits = 0.0, 0.0, 0.0, []
            for k in range(num_parts):
                t_visit = time.time()
                data = store.read_slab(k)
                t_read = time.time()
                # The read of the next slab starts once this slab is on the GPU.
                after_copy = None
                if k + 1 < num_parts or iteration + 1 < max_iterations:
                    after_copy = functools.partial(store.prefetch, (k + 1) % num_parts)
                start_gpu_peaks()
                result = visit(parts[k], data, partitions, sequence[iteration], rng, order=orders[k],
                               after_copy=after_copy, counted_rows=0 if row_counts is None else row_counts[k])
                allocated, reserved = gpu_peaks()
                del data
                store.write_slab(k, result['x'], result['e'])
                change_l1 += result['change_l1']
                recon_l1 += result['slab_l1']
                sq_error += result['sq_error']
                visits.append({'slab': k, 'seconds': round(time.time() - t_visit, 2),
                               'read_wait_seconds': round(t_read - t_visit, 2),
                               **{name: round(result[name], 2)
                                  for name in ('to_device_seconds', 'solve_seconds', 'to_host_seconds')},
                               'kernel_order': result['kernel_order'],
                               'gpu_allocated_GiB': max(allocated, default=None),
                               'gpu_reserved_GiB': max(reserved, default=None)})
                del result
            io = store.take_io_log()
            change_pct = 100.0 * change_l1 / recon_l1 if recon_l1 > 0 else 0.0
            entry = {'iteration': iteration + 1, 'change_pct': change_pct,
                     'weighted_sq_error': sq_error if row_counts is not None else None,
                     'weighted_rms_error': rms(sq_error if row_counts is not None else None),
                     'seconds': round(time.time() - t_iteration, 2),
                     'gpu_allocated_GiB': max((v['gpu_allocated_GiB'] or 0.0) for v in visits),
                     'gpu_reserved_GiB': max((v['gpu_reserved_GiB'] or 0.0) for v in visits),
                     'host_peak_GB': round(host_peak_bytes() / GB, 2),
                     'read_wait_seconds': round(sum(v['read_wait_seconds'] for v in visits), 2),
                     'solve_seconds': round(sum(v['solve_seconds'] for v in visits), 2)}
            for kind in ('read', 'write'):
                entry[f'{kind}_GB'] = round(sum(n for name, _k, n, _t in io if name == kind) / GB, 2)
                entry[f'{kind}_seconds'] = round(sum(t for name, _k, _n, t in io if name == kind), 2)
            entry['visits'] = visits
            record['iterations'].append(entry)
            save_json(record_path, record)
            error_text = '' if entry['weighted_rms_error'] is None else \
                f', weighted RMS error {entry["weighted_rms_error"]:.6g}'
            print(f'iteration {iteration + 1}: change {change_pct:.3f}%{error_text}, {entry["seconds"]:.1f} s '
                  f'(solver {entry["solve_seconds"]:.1f} s, waiting for reads {entry["read_wait_seconds"]:.1f} s), '
                  f'GPU peak {entry["gpu_reserved_GiB"]:.1f} GiB reserved, host peak {entry["host_peak_GB"]:.1f} GB',
                  flush=True)
            if change_pct < stop_threshold_change_pct:
                break

        store.finish()
        t_output = time.time()
        sink = VolumeSink(output_file, recon_shape, resume=False)
        for slice_lo, slice_hi, _row_lo, _row_hi in plan:
            sink.write(np.transpose(store.read('x', slice_lo, slice_hi), (1, 2, 0)), slice_lo)
        if sink.is_hdf5:
            recon_params = {'method': method, 'num_parts': num_parts, 'weights': weights,
                            'max_iterations': max_iterations, 'num_iterations': len(record['iterations']),
                            'stop_threshold_change_pct': stop_threshold_change_pct}
            write_recon_attributes(sink, model.get_recon_dict(recon_params=recon_params, save_log=False))
        sink.close()
        record['output_seconds'] = round(time.time() - t_output, 1)
    finally:
        store.close(remove=not keep_work_files)
        source.close()
        if weights_source is not None:
            weights_source.close()

    record['finished'] = True
    record['seconds'] = round(time.time() - t_start, 1)
    save_json(record_path, record)
    print(f'\nfinished: {len(record["iterations"])} iteration(s) of {num_parts} {part_name}(s), '
          f'{record["seconds"]:.0f} s, peak host RSS {peak_host_bytes() / GB:.0f} GB; output {output_file}')
    return record
