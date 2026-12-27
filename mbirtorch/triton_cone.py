"""This module holds hand-written Triton kernels for the cone beam back and
forward projections.

Each wrapper function in this module projects one batch of views.  It replaces a torch
function with the same signature: :func:`mbirtorch.cone_beam._cone_back_view_batch` or
:func:`mbirtorch.cone_beam._cone_forward_view_batch`.  The results match the torch
functions to a relative error of 1e-5, or 1e-4 when coeff_power is 2.  The forward kernel
adds with atomic operations, so its results can differ from run to run by float rounding.
The module imports without triton.  Only a call to a wrapper needs triton.
"""

import contextlib
import math

import torch

from ._utils import check_int32_indices, padded_kernel_width
from .cone_beam import (_cone_back_view_batch, _cone_horizontal_data,
                        _cone_vertical_affine)
from .projectors import KernelOrder, compile_serialized

_F32 = torch.float32

try:
    import triton
    import triton.language as tl
except ImportError:                        # Triton is missing, as on macOS or a CPU build.
    triton = None

    class _NoTritonLanguage:
        """This class is used in place of ``triton.language`` when triton is not
        installed.  The module reads only ``constexpr`` from it at import time."""
        constexpr = None

    tl = _NoTritonLanguage()


def _jit(fn):
    """This function applies ``triton.jit`` when triton is installed, and
    otherwise returns the function unchanged."""
    return fn if triton is None else triton.jit(fn)


def _tl_builtin(name):
    """This function returns the ``triton.language`` builtin function ``name``.  The
    function looks for the name in both ``tl`` and ``tl.math``.  It returns None when triton
    is not installed.
    """
    fn = getattr(tl, name, None)
    if fn is None:
        fn = getattr(getattr(tl, 'math', None), name, None)
    return fn


_tl_abs = _tl_builtin('abs')
_tl_floor = _tl_builtin('floor')
_tl_sqrt = _tl_builtin('sqrt')
# tl.static_range gives the tap loops a loop count fixed at compile time.  The code uses
# plain range when the installed triton has no static_range.
_tap_range = _tl_builtin('static_range') or range

# This is the architecture of the AMD GPUs MI210, MI250, and MI250X.
MI200_ARCHITECTURE = 'gfx90a'
# These six constants are for the back kernels of cone beam and multi-axis parallel beam.
# The function _back_slice_ranges uses them.
# One program computes at most this many slices of a pixel.  The number of GPU registers limits it.
# This constant matters only for GPUs with 64 threads in a warp.
BACK_BLOCK_SLICES = 512
# The threads that run together compute at least this many adjacent slices.  With 8 adjacent slices,
# the cone kernel took 33% longer for 32 slices on an H100, and 36% longer on an MI210 (2026-12-26).
BACK_MIN_GROUP_SLICES = 16
# This fraction of the last program's slices can be beyond the last slice of the volume.  One such
# program is about as fast as two smaller programs (estimated from times on both GPUs, 2026-12-26).
BACK_EMPTY_FRACTION = 0.25
# If a footprint has more than 3 channels or more than 3 rows, one thread computes several slices
# only if it loads at most this many values from each view.  With more values, most kernels took
# longer on an H100 and on an MI210.  For voxels of twice the default size, 16 slices per thread
# took 83% longer than 2 on an H100 (2026-12-27).
BACK_MAX_LOADS = 72
# If a launch computes fewer voxels than this number, the GPU runs most of the programs at the same
# time.  Small programs are then faster than large ones, and one launch is faster than several.  Of
# several numbers from 200,000 to 1,000,000, this one was the best on an H100 and on an MI210
# (2026-12-27).
BACK_SMALL_LAUNCH_VOXELS = 700_000
# In such a launch, one thread computes at most this many slices.
BACK_SMALL_LAUNCH_MAX_GROUPS = 2

# One thread of the cone back kernel computes at most this many slices.  With 8 slices, the kernel
# took 29% longer for 1008 slices on an H100 (2026-12-26).
CONE_BACK_MAX_GROUPS = 16
CONE_BACK_NUM_WARPS = 4
CONE_BACK_NUM_STAGES = 1
# On the MI200 series, the compiler plans for exactly this many warps on one SIMD unit.  Each warp
# can then use up to 168 registers, so the kernel starts more loads before it waits for their
# values.  This value was the fastest one from 1 to 4 on an MI210 (2026-12-27).
CONE_BACK_MI200_WAVES_PER_EU = 3
# Programs with fewer groups of slices do not use this option.  With it, the back projection of 16
# slices on an MI210 took 12% longer for one subset of the pixels, and 21% less time for all pixels
# (2026-12-27).
CONE_BACK_MI200_MIN_GROUPS = 2
# The number of views in a batch when the model's view_batch_size is None.  The calling
# code may use a smaller batch to fit in memory.
CONE_BACK_VIEW_CHUNK = 128

CONE_FWD_BLOCK_P = 8
CONE_FWD_BLOCK_R = 128
CONE_FWD_NUM_WARPS = 8
CONE_FWD_NUM_STAGES = 1
CONE_FWD_MIN_TILE = 8
CONE_FWD_VIEW_CHUNK = 128
# The programs that compute the same pixels in this many views have consecutive numbers.
CONE_FWD_VIEW_GROUP = 4

# HIP, the library that starts kernels on AMD GPUs, does not support this many threads in one
# dimension of a launch.
HIP_THREAD_LIMIT = 2 ** 32

# This set holds the launch keys whose triton compilation has finished in this process.
# A key starts with the kernel name and holds the integer arguments and the constexprs.
_COMPILED_LAUNCH_KEYS = set()


@_jit
def _cone_back_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                      m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                      sino_ptr, out_ptr,
                      num_views, num_pixels, num_channels, row_stride, band_len,
                      slice_start, first_slice, sino_view_stride,
                      delta_voxel_slice, slice_center, inv_sdd, num_rows_f,
                      DET_CHANNEL_RADIUS: tl.constexpr, DET_ROW_RADIUS: tl.constexpr,
                      FIRST_ROW: tl.constexpr,
                      COEFF_POWER: tl.constexpr, ACCUMULATE: tl.constexpr,
                      BLOCK_P: tl.constexpr, GROUPS: tl.constexpr, GROUP_SLICES: tl.constexpr,
                      REUSE_CENTER: tl.constexpr):
    """This function is the Triton back projection kernel.  Each Triton program computes
    ``BLOCK_P`` pixels and ``GROUPS`` groups of ``GROUP_SLICES`` adjacent slices of the output.

        out[p, l] = sum over views v, row taps tr, channel taps tc of
                    Wrow[v, p, l, tr] * Wchan[v, p, tc]
                    * sino[v, c(v, p) + tc, m(v, p, l) + tr]

    The kernel computes both sets of weights from arrays indexed by (view, pixel).  The
    output covers a contiguous range of slices.  ``band_len`` is the number of slices in this
    range, padded by the wrapper.  The kernel masks pixel indices at or beyond ``num_pixels``.
    When ``ACCUMULATE`` is True, the kernel adds its result to the values already in ``out``.
    One launch computes the slices of the output from ``first_slice`` on.  The size of the grid
    sets their number.

    ``sino_ptr`` points to the views with shape (views, channels, ``row_stride``).  Detector
    row 0 is the row ``FIRST_ROW`` of each channel.  The rows before it and after the last
    detector row hold zeros.  A tap outside the detector rows reads one of these zeros, so the
    kernel does not test the row.

    Each thread computes one pixel and one slice of every group.  Threads that run together
    compute adjacent slices, so each of their load instructions reads adjacent detector rows.
    These rows are in fewer cache lines than the rows of slices that are far apart.

    If ``REUSE_CENTER`` is True, a tap with weight zero reads the center channel again.  The values
    of this channel are usually in the cache.  This is faster on the MI200 series, but not on an
    H100.
    """
    # The tiles have the shape (GROUPS, BLOCK_P, GROUP_SLICES).
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)     # (BLOCK_P,)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)       # (GROUPS,)
    l_offs = (first_slice + groups[:, None] * GROUP_SLICES
              + tl.arange(0, GROUP_SLICES)[None, :])[:, None, :]    # (GROUPS, 1, GROUP_SLICES)
    p_mask = p_offs < num_pixels
    tile_mask = p_mask[None, :, None] & (l_offs < band_len)

    # k is the slice index of each output column in the full volume.  The row map and z
    # are computed from slice 0 of the full volume, so a slice range only limits k.
    k = (slice_start + l_offs).to(tl.float32)
    z_at_k = delta_voxel_slice * (k - slice_center)

    acc = tl.zeros((GROUPS, BLOCK_P, GROUP_SLICES), dtype=tl.float32)
    for v in range(num_views):
        # These indices fit in int32, because the wrapper calls check_int32_indices.
        pix_base = v * num_pixels + p_offs
        n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
        centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
        w_p_c = tl.load(w_p_c_ptr + pix_base, mask=p_mask, other=0.0)
        weight_scale = tl.load(weight_scale_ptr + pix_base, mask=p_mask,
                               other=0.0)
        m0 = tl.load(m0_ptr + pix_base, mask=p_mask, other=0.0)
        w_p_r = tl.load(w_p_r_ptr + pix_base, mask=p_mask, other=0.0)
        elevation_mag = tl.load(elevation_mag_ptr + pix_base, mask=p_mask, other=0.0)
        z_offset = tl.load(z_offset_ptr + v)

        # m is the detector row of slice k.  inv_cos_phi is the cone angle factor, computed
        # from the tangent of the elevation angle, elevation_mag * z / source_detector_dist.
        m = m0[None, :, None] + w_p_r[None, :, None] * k
        m_center = _tl_floor(m + 0.5)                        # Ties carry zero weight.
        # The center is clamped so that every row tap stays within the rows of its channel.  The
        # clamp comes before the integer conversion, because conversion from float to int is
        # undefined outside the int32 range.
        m_center = tl.minimum(tl.maximum(m_center, -1.0 - DET_ROW_RADIUS),
                              num_rows_f + DET_ROW_RADIUS)
        m_dist = m - m_center
        center_row = m_center.to(tl.int32)
        v_det = elevation_mag[None, :, None] * (z_at_k + z_offset)
        inv_cos_phi = _tl_sqrt(1.0 + (v_det * inv_sdd) * (v_det * inv_sdd))
        l_max_r = tl.minimum(w_p_r, 1.0)[None, :, None]
        sino_view_ptr = sino_ptr + v * sino_view_stride
        center_chan = tl.minimum(tl.maximum(centers, 0), num_channels - 1)

        for tr in _tap_range(-DET_ROW_RADIUS, DET_ROW_RADIUS + 1):
            w_row = tl.maximum((w_p_r[None, :, None] + 1.0) / 2.0 - _tl_abs(m_dist - tr), 0.0)
            # coeff_power must be applied after the cone angle factor.
            w_row = tl.minimum(w_row, l_max_r) * inv_cos_phi
            if COEFF_POWER == 2:
                w_row = w_row * w_row

            row_vals = tl.zeros((GROUPS, BLOCK_P, GROUP_SLICES), dtype=tl.float32)
            for tc in _tap_range(0, 2 * DET_CHANNEL_RADIUS + 1):
                # The weight is zero where the tap is outside the detector.  Then the
                # index is clamped into range.
                n_tap = centers + (tc - DET_CHANNEL_RADIUS)
                w_chan = tl.maximum((w_p_c + 1.0) / 2.0
                                    - _tl_abs(n_p - n_tap.to(tl.float32)), 0.0)
                w_chan = tl.minimum(w_chan, tl.minimum(w_p_c, 1.0)) * weight_scale
                w_chan = tl.where((n_tap >= 0) & (n_tap < num_channels),
                                  w_chan, 0.0)
                if COEFF_POWER == 2:
                    w_chan = w_chan * w_chan
                if REUSE_CENTER:
                    n_chan = tl.where(w_chan != 0.0, n_tap, center_chan)
                else:
                    n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
                # The views have the channel axis before the row axis.  The row axis is
                # contiguous, so each tile reads nearly consecutive addresses.
                chan_ptr = sino_view_ptr + n_chan * row_stride
                # The clamps keep every address inside the sinogram, so this load needs no mask.
                vals = tl.load((chan_ptr[None, :, None] + center_row) + (FIRST_ROW + tr))
                row_vals = row_vals + w_chan[None, :, None] * vals
            acc = acc + w_row * row_vals

    # If Triton knows that the slices are adjacent in the output, it gives 4 adjacent slices to
    # each thread in the whole kernel.  The threads of a warp then read detector rows that are far
    # apart, and the kernel is slower.  This step is always 1, but Triton does not know its value.
    step = (row_stride > 0).to(tl.int32)
    out_ptrs = out_ptr + p_offs.to(tl.int64)[None, :, None] * band_len + l_offs * step
    if ACCUMULATE:
        # This float32 sum equals torch's add_ of the stored array and this result.
        acc = tl.load(out_ptrs, mask=tile_mask, other=0.0) + acc
    tl.store(out_ptrs, acc, mask=tile_mask)


def _next_pow2(n):
    return 1 << (max(int(n), 1) - 1).bit_length()


def _tile_size(cap, extent, min_tile):
    """This function returns the tile size for an axis of length ``extent``.  The tile size
    is a power of two.  It equals ``cap``, reduced for a shorter axis, but it is never less
    than ``min_tile``.
    """
    return max(int(min_tile), min(int(cap), _next_pow2(extent)))


def _back_slice_ranges(num_slices, num_pixels, det_channel_radius, det_row_radius, num_warps,
                       max_groups):
    """This function divides the slices of a back projection into ranges.  A wrapper launches the
    back kernel once for each range.

    One program computes ``BLOCK_P`` pixels and ``GROUPS`` groups of ``GROUP_SLICES`` adjacent
    slices.  Each of its threads computes one pixel and one slice of every group.  Large programs
    are the fastest if a launch computes many voxels.  But the last program of a range can also
    compute slices beyond the last slice, and this work is wasted.  The function therefore uses
    smaller programs for the last slices.  If a launch computes few voxels, the function returns
    only one range with small programs.

    ``num_slices`` is a multiple of 16.  The footprint of a voxel has ``2 * det_channel_radius + 1``
    channels and ``2 * det_row_radius + 1`` rows.  ``num_warps`` is the number of warps of a program.
    ``max_groups`` is the largest number of groups for a footprint of 3 channels and 3 rows.  A
    larger footprint gets fewer groups.  The function returns a list with one entry for each range.
    The entry has the first slice of the range, the number of programs along the slices, and a
    dictionary with the three sizes.
    """
    threads_per_warp = triton.runtime.driver.active.get_current_target().warp_size
    max_groups = min(max_groups, BACK_BLOCK_SLICES // threads_per_warp)
    if det_channel_radius > 1 or det_row_radius > 1:
        num_taps = (2 * int(det_channel_radius) + 1) * (2 * int(det_row_radius) + 1)
        max_groups = min(max_groups, max(1, BACK_MAX_LOADS // num_taps))
    small_launch = int(num_pixels) * num_slices < BACK_SMALL_LAUNCH_VOXELS
    if small_launch:
        max_groups = min(max_groups, BACK_SMALL_LAUNCH_MAX_GROUPS)
    max_groups = _next_pow2(max_groups + 1) // 2        # This is a power of two.
    block_slices = min(max_groups * threads_per_warp, _next_pow2(num_slices))
    ranges, first_slice = [], 0
    while first_slice < num_slices:
        full_programs = (num_slices - first_slice) / block_slices
        num_programs = (math.ceil(full_programs) if small_launch
                        else int(full_programs + BACK_EMPTY_FRACTION))
        if num_programs > 0:
            groups = min(max_groups, block_slices // BACK_MIN_GROUP_SLICES)
            group_slices = block_slices // groups
            block_p = num_warps * threads_per_warp // group_slices
            ranges.append((first_slice, num_programs,
                           dict(BLOCK_P=block_p, GROUPS=groups, GROUP_SLICES=group_slices)))
            first_slice += num_programs * block_slices
        block_slices //= 2
    return ranges


def _cone_kernel_order(num_rows, num_channels, det_row_radius):
    """This function returns the :class:`mbirtorch.projectors.KernelOrder` of the cone kernels.

    The order has as many rows of zeros as the back kernel needs.  This kernel keeps the center
    row at most ``det_row_radius`` + 1 rows outside the detector, and it reads ``det_row_radius``
    rows on each side of the center row.
    """
    return KernelOrder(num_rows, num_channels, row_margin=2 * int(det_row_radius) + 1)


def _padded_accumulator(accumulate_into, num_pixels, band_len, launch_band, device,
                        first_column=0):
    """This function returns the (num_pixels, launch_band) array that holds
    ``accumulate_into``, so that a back kernel can add into it.

    A back kernel wrapper returns ``band_len`` columns of a (num_pixels, launch_band) array.
    The first of them is the column ``first_column``.  The function returns None when
    ``accumulate_into`` is not such an output.
    """
    a = accumulate_into
    start = a.storage_offset() - int(first_column)
    if (a.dtype != _F32 or a.device != device or start < 0
            or tuple(a.shape) != (int(num_pixels), int(band_len))
            or tuple(a.stride()) != (int(launch_band), 1)):
        return None
    needed_bytes = (start + int(num_pixels) * int(launch_band)) * 4
    if a.untyped_storage().nbytes() < needed_bytes:
        return None
    return a.as_strided((int(num_pixels), int(launch_band)), (int(launch_band), 1), start)


@torch.compiler.disable
def _cone_back_view_batch_triton(sino_batch, pixel_indices, view_params_batch,
                                 num_rows_r, num_channels, num_recon_rows,
                                 num_recon_cols, num_slices, delta_voxel,
                                 delta_voxel_row, delta_voxel_slice,
                                 delta_det_channel, delta_det_row,
                                 det_channel_offset, det_row_offset,
                                 recon_slice_offset, magnification,
                                 source_detector_dist, use_curved_detector,
                                 det_channel_radius, det_row_radius,
                                 vox_slice_radius, coeff_power=1,
                                 slice_start=0, band_slices=None, plan=None,
                                 accumulate_into=None, kernel_order=None):
    """This function computes the cone beam back projection of one batch of views with
    Triton.  It replaces :func:`mbirtorch.cone_beam._cone_back_view_batch`.

    The function has the same signature and returns the same (P, band_slices) tensor.  Each
    call allocates a new output tensor, so the caller may add into it in place.  When the
    number of slices is not a multiple of 16, the output is a strided view.  torch.compile
    does not compile this function.  The function ignores ``vox_slice_radius`` and ``plan``.

    ``accumulate_into`` is None or the output of an earlier call with the same pixels and
    slices.  If it is given, the function adds this batch to it in place and returns it.

    ``kernel_order`` is None, or the :class:`mbirtorch.projectors.KernelOrder` in which
    ``sino_batch`` is stored.  If it is given, the kernel reads ``sino_batch`` without a copy.
    """
    if triton is None:
        raise RuntimeError('the Triton cone back body was called without '
                           'triton installed; the selection in '
                           'ConeBeamModel._view_batch_bodies should have kept '
                           'the torch body (see kernel_availability).')
    # The kernel supports only coeff_power 1 and 2.
    if coeff_power not in (1, 2):
        if kernel_order is not None:
            sino_batch = kernel_order.usual_view(sino_batch)
        block = _cone_back_view_batch(
            sino_batch, pixel_indices, view_params_batch, num_rows_r,
            num_channels, num_recon_rows, num_recon_cols, num_slices,
            delta_voxel, delta_voxel_row, delta_voxel_slice, delta_det_channel,
            delta_det_row, det_channel_offset, det_row_offset,
            recon_slice_offset, magnification, source_detector_dist,
            use_curved_detector, det_channel_radius, det_row_radius,
            vox_slice_radius, coeff_power=coeff_power, slice_start=slice_start,
            band_slices=band_slices, plan=plan)
        return block if accumulate_into is None else accumulate_into.add_(block)

    angles = view_params_batch[:, 0]
    z_shifts = view_params_batch[:, 1]
    n_p, centers, w_p_c, weight_scale, pixel_mag, elevation_mag = _cone_horizontal_data(
        pixel_indices, angles, num_recon_rows, num_recon_cols, num_channels,
        delta_voxel, delta_voxel_row, delta_det_channel, det_channel_offset,
        magnification, source_detector_dist, use_curved_detector)
    m0, w_p_r, z_offset = _cone_vertical_affine(
        pixel_mag, z_shifts, num_slices, delta_voxel_slice, delta_det_row,
        det_row_offset, recon_slice_offset, num_rows_r)

    num_views, num_pixels = n_p.shape
    band_len = int(num_slices if band_slices is None else band_slices)
    # The kernel runs on a slice count rounded up to a multiple of 16.  Every
    # slice count passed to the kernel uses this value.
    launch_band = padded_kernel_width(band_len)
    if kernel_order is None:
        kernel_order = _cone_kernel_order(num_rows_r, num_channels, det_row_radius)
        sino_t = kernel_order.stored_copy(sino_batch)
    else:
        sino_t = sino_batch
    check_int32_indices(num_views, num_pixels, num_channels * kernel_order.stored_rows)
    contract = [t.contiguous() for t in (n_p, centers, w_p_c, weight_scale,
                                         m0, w_p_r, elevation_mag, z_offset)]
    target = (None if accumulate_into is None else _padded_accumulator(
        accumulate_into, num_pixels, band_len, launch_band, sino_batch.device))
    out = target if target is not None else torch.empty(
        (num_pixels, launch_band), dtype=_F32, device=sino_batch.device)

    inv_sdd = (0.0 if math.isinf(float(source_detector_dist))
               else 1.0 / float(source_detector_dist))
    # The number of slices, launch_band, also sets the sizes of the programs.
    launch_key = ('back', sino_batch.device.index, int(det_channel_radius),
                  int(det_row_radius), int(coeff_power), target is not None,
                  int(num_views), int(num_pixels), int(num_channels),
                  kernel_order.stored_rows, launch_band, int(slice_start))
    first_launch = launch_key not in _COMPILED_LAUNCH_KEYS
    compile_lock = compile_serialized() if first_launch else contextlib.nullcontext()
    # A Triton launch runs on the current CUDA device of the thread, which is device 0 in a
    # worker thread.  The device context makes the launch run on the device of the tensors.
    with torch.cuda.device(sino_batch.device), compile_lock:
        on_mi200 = _is_mi200()
        for first_slice, num_programs, sizes in _back_slice_ranges(
                launch_band, num_pixels, det_channel_radius, det_row_radius,
                CONE_BACK_NUM_WARPS, CONE_BACK_MAX_GROUPS):
            options = {}
            if on_mi200 and sizes['GROUPS'] >= CONE_BACK_MI200_MIN_GROUPS:
                # Triton accepts this option only for AMD GPUs.
                options['waves_per_eu'] = CONE_BACK_MI200_WAVES_PER_EU
            _cone_back_kernel[-(-num_pixels // sizes['BLOCK_P']), num_programs](
                *contract, sino_t, out,
                int(num_views), int(num_pixels), int(num_channels),
                kernel_order.stored_rows, launch_band, int(slice_start), first_slice,
                int(num_channels) * kernel_order.stored_rows,
                float(delta_voxel_slice), (int(num_slices) - 1) / 2.0, inv_sdd,
                float(num_rows_r),
                DET_CHANNEL_RADIUS=int(det_channel_radius),
                DET_ROW_RADIUS=int(det_row_radius), FIRST_ROW=kernel_order.first_row,
                COEFF_POWER=int(coeff_power),
                ACCUMULATE=target is not None, **sizes, REUSE_CENTER=on_mi200,
                num_warps=CONE_BACK_NUM_WARPS, num_stages=CONE_BACK_NUM_STAGES, **options)
    _COMPILED_LAUNCH_KEYS.add(launch_key)
    if target is not None:
        return accumulate_into
    # This slice removes the padded columns.  The result is a strided view, and each
    # row of the view is contiguous.
    block = out if launch_band == band_len else out[:, :band_len]
    # An accumulate_into without the layout of a kernel output receives the new result here.
    return block if accumulate_into is None else accumulate_into.add_(block)


# maybe_compile reads this attribute and does not compile the function.
_cone_back_view_batch_triton._mbirtorch_no_compile = True
# The projection loop reads this attribute and passes its running sum as accumulate_into.
_cone_back_view_batch_triton._adds_into_output = True
# The projection loop reads this attribute.  The function accepts a sinogram in this order.
_cone_back_view_batch_triton._kernel_order = _cone_kernel_order


def _cone_back_view_batch_cost(num_pixels, num_band_rows, args):
    """This function returns the GPU memory, in bytes, that each view uses in one batch of
    the back kernel.  It also returns the default number of views in a batch.

    The calling code reads this function through the ``_view_batch_cost`` attribute.  Each
    view uses 48 bytes per pixel for geometry arrays.  Each view also uses a copy of its
    sinogram plane with the channel axis first.
    """
    kernel_order = _cone_kernel_order(num_band_rows, args['num_channels'], args['det_row_radius'])
    plane_bytes = 4 * kernel_order.num_channels * kernel_order.stored_rows
    return 48 * int(num_pixels) + plane_bytes, CONE_BACK_VIEW_CHUNK


_cone_back_view_batch_triton._view_batch_cost = _cone_back_view_batch_cost


def _cone_back_view_peak_bytes(num_pixels, num_band_rows, args):
    """This function returns the peak memory in bytes that one view of a batch uses in the
    back kernel.  The memory estimate uses this value.  The view batch size uses
    :func:`_cone_back_view_batch_cost` instead.

    At its peak, ``_cone_horizontal_data`` holds 11 arrays with one 4 byte entry for
    each view and pixel.  Each view therefore uses 44 bytes per pixel.  Each view also uses
    its copy of the sinogram plane.
    """
    # With zero pixels, the cost function returns the bytes of the sinogram view alone.
    plane_bytes = _cone_back_view_batch_cost(0, num_band_rows, args)[0]
    return 44 * int(num_pixels) + plane_bytes


_cone_back_view_batch_triton._view_peak_bytes = _cone_back_view_peak_bytes


def _is_mi200():
    """This function returns True if the current GPU is an AMD GPU of the MI200 series."""
    return triton.runtime.driver.active.get_current_target().arch == MI200_ARCHITECTURE


def _use_add_assembly():
    """This function returns True on AMD GPUs of the MI200 series.  Triton 3.8 and 3.9 compile an
    atomic addition to a loop for these GPUs.  The forward kernels for cone beam and multi-axis
    parallel beam use an assembly instruction instead.

    The default forward kernel for ordinary parallel beam needs no atomic additions.
    """
    return _is_mi200()


def _forward_num_warps(cap, num_values):
    """This function returns the number of warps of a forward kernel, which is at most ``cap``.

    ``num_values`` is the number of values that a program computes at once.  A program does not get
    more threads than this number.  With the assembly instruction, the additional threads would add
    some values twice.
    """
    threads_per_warp = triton.runtime.driver.active.get_current_target().warp_size
    return min(int(cap), int(num_values) // threads_per_warp)


def _forward_grid(num_pixels, num_views, block_p, view_group, num_warps):
    """This function returns the grid of a forward kernel and the number of views in a group.

    The programs for the same ``block_p`` pixels in ``view_group`` views have consecutive numbers.
    With many pixels, an AMD GPU does not support so many threads in the first dimension of the
    grid.  The groups then have one view.
    """
    target = triton.runtime.driver.active.get_current_target()
    num_blocks = -(-int(num_pixels) // block_p)
    num_threads = num_blocks * view_group * num_warps * target.warp_size
    if target.backend == 'hip' and num_threads >= HIP_THREAD_LIMIT:
        view_group = 1
    return (num_blocks * view_group, -(-int(num_views) // view_group)), view_group


@_jit
def _atomic_add(pointers, values, mask, ADD_ASSEMBLY: tl.constexpr):
    """This function adds ``values`` to the float32 numbers at ``pointers`` where ``mask`` is True.

    Several Triton programs can add to the same number at the same time.  If ``ADD_ASSEMBLY`` is
    True, the function uses an instruction of AMD GPUs that Triton does not use.  This instruction
    needs an array in the GPU's own memory, where PyTorch stores its tensors.  It also needs at
    least as many values as the program has threads (see ``_forward_num_warps``).
    """
    if ADD_ASSEMBLY:
        # The first two lines turn off the threads whose mask is False.  The last line turns
        # them on again.
        tl.inline_asm_elementwise(
            asm="v_cmp_ne_u32_e32 vcc, 0, $3\n"
                "s_and_saveexec_b64 $0, vcc\n"
                "global_atomic_add_f32 $1, $2, off\n"
                "s_mov_b64 exec, $0",
            constraints="=&s,v,v,v,~{vcc},~{scc},~{memory}",
            args=[pointers.to(tl.int64), values, mask.to(tl.int32)],
            dtype=tl.int64, is_pure=False, pack=1)
    else:
        # Relaxed ordering is enough, because no program reads the output while the kernel
        # runs.  The default ordering, acq_rel, also orders each add against the other
        # memory accesses.  Relaxed ordering made the cone kernel 1.7 times as fast on an H100
        # under Triton 3.8 and 3.9 (2026-11-27).
        tl.atomic_add(pointers, values, sem="relaxed", mask=mask)


@_jit
def _cone_forward_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                         m0_ptr, w_p_r_ptr, elevation_mag_ptr, z_offset_ptr,
                         values_ptr, out_ptr,
                         num_views, num_pixels, num_channels, num_rows, row_stride, band_len,
                         slice_start, out_view_stride,
                         delta_voxel_slice, slice_center, inv_sdd,
                         k_center_lo, k_center_hi,
                         DET_CHANNEL_RADIUS: tl.constexpr,
                         VOX_SLICE_RADIUS: tl.constexpr, VIEW_GROUP: tl.constexpr,
                         BLOCK_P: tl.constexpr, BLOCK_R: tl.constexpr,
                         ADD_ASSEMBLY: tl.constexpr):
    """This function is the Triton forward projection kernel.  Each Triton program computes
    one block of pixels and one view.  It computes all detector rows, ``BLOCK_R`` at a time.

        out[v, c, m] += sum over pixels p, channel taps tc, slice taps tk of
                        Wchan[v, p, tc] * Wslice[v, p, m, tk] / cos_phi
                        * values[p, k(v, p, m) + tk]

    The kernel maps detector row m to slice ``k = (m - m0) / W_p_r``.  The output has
    shape (Vb, C, R), with the channel axis before the row axis.  The wrapper transposes it.
    ``row_stride`` is the distance between two channels in memory.  ``num_rows`` is the row count
    padded by the wrapper.  The kernel masks pixel indices at or beyond ``num_pixels``, and the
    wrapper removes the padded rows.

    ``VIEW_GROUP`` consecutive programs compute the same pixels in different views.  The GPU
    runs them at about the same time.  They read nearly the same voxels, so the L2 cache can
    serve many of the reads.
    """
    v = tl.program_id(1) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
    if v >= num_views:                     # The last group can have fewer views.
        return
    p_offs = tl.program_id(0) // VIEW_GROUP * BLOCK_P + tl.arange(0, BLOCK_P)  # (BLOCK_P,)
    p_mask = p_offs < num_pixels

    # These indices fit in int32, because the wrapper calls check_int32_indices.
    pix_base = v * num_pixels + p_offs
    n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
    centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
    w_p_c = tl.load(w_p_c_ptr + pix_base, mask=p_mask, other=0.0)
    weight_scale = tl.load(weight_scale_ptr + pix_base, mask=p_mask, other=0.0)
    m0 = tl.load(m0_ptr + pix_base, mask=p_mask, other=0.0)
    # The fill value is 1.0, not 0.0.  A masked pixel divides by w_p_r, and 0/0 would give
    # a NaN in the float to int conversion below.
    w_p_r = tl.load(w_p_r_ptr + pix_base, mask=p_mask, other=1.0)
    elevation_mag = tl.load(elevation_mag_ptr + pix_base, mask=p_mask, other=0.0)
    z_offset = tl.load(z_offset_ptr + v)

    # These values are the same for every detector row.
    slope = w_p_r[:, None]                                          # (BLOCK_P, 1)
    l_max_r = tl.minimum(w_p_r, 1.0)[:, None]
    # The tangent of the elevation angle is elevation_mag * z / source_detector_dist, as in
    # the back kernel.  It is a linear function of the slice index.  tan_center is its value
    # at the center slice, and tan_step is the difference between two neighboring slices.
    tan_step = (elevation_mag * inv_sdd * delta_voxel_slice)[:, None]
    tan_slice_0 = (elevation_mag * inv_sdd
                   * (z_offset - delta_voxel_slice * slice_center))[:, None]
    column_ptr = (values_ptr + p_offs.to(tl.int64) * band_len)[:, None]
    out_view_ptr = out_ptr + v * out_view_stride

    for row_start in range(0, num_rows, BLOCK_R):
        r_offs = row_start + tl.arange(0, BLOCK_R)                  # (BLOCK_R,)
        r_mask = r_offs < num_rows
        tile_mask = p_mask[:, None] & r_mask[None, :]

        # This code maps each detector row to a fractional slice index.
        k_m = (r_offs.to(tl.float32)[None, :] - m0[:, None]) * (1.0 / slope)
        k_center = _tl_floor(k_m + 0.5)                          # Ties carry zero weight.
        # The center is clamped before the integer conversion, because conversion from float to
        # int is undefined outside the int32 range.
        k_center = tl.minimum(tl.maximum(k_center, k_center_lo), k_center_hi)
        # center_slice is the index of the center slice in ``values``.
        center_slice = k_center.to(tl.int32) - slice_start
        # m_p is the offset of the center slice from the row, in units of detector rows.
        m_p = slope * (k_center - k_m)
        tan_center = tan_slice_0 + tan_step * k_center

        det_col = tl.zeros((BLOCK_P, BLOCK_R), dtype=tl.float32)
        for tk in _tap_range(-VOX_SLICE_RADIUS, VOX_SLICE_RADIUS + 1):
            w_slice = tl.maximum((slope + 1.0) / 2.0 - _tl_abs(m_p + slope * tk), 0.0)
            w_slice = tl.minimum(w_slice, l_max_r)
            # The cone angle factor uses the slice of the tap, not the detector row.
            tan_phi = tan_center + tan_step * tk
            inv_cos_phi = _tl_sqrt(1.0 + tan_phi * tan_phi)
            # A tap outside the slice range reads no value and adds zero.  A negative index is
            # a large number as an unsigned integer, so one comparison tests both ends of the
            # range.
            in_band = (center_slice + tk).to(tl.uint32) < band_len
            vals = tl.load((column_ptr + center_slice) + tk, mask=tile_mask & in_band,
                           other=0.0)
            det_col = det_col + w_slice * (vals * inv_cos_phi)

        # This loop adds each channel tap into the output with one atomic add.
        for tc in _tap_range(0, 2 * DET_CHANNEL_RADIUS + 1):
            # This is the same trapezoid weight as in the back kernel.  The atomic mask skips
            # taps outside the detector and taps with zero weight.
            n_tap = centers + (tc - DET_CHANNEL_RADIUS)
            w_chan = tl.maximum((w_p_c + 1.0) / 2.0
                                - _tl_abs(n_p - n_tap.to(tl.float32)), 0.0)
            w_chan = tl.minimum(w_chan, tl.minimum(w_p_c, 1.0)) * weight_scale
            n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
            out_ptrs = (out_view_ptr + n_chan * row_stride)[:, None] + r_offs[None, :]
            _atomic_add(out_ptrs, w_chan[:, None] * det_col,
                        tile_mask & ((n_tap >= 0) & (n_tap < num_channels)
                                     & (w_chan != 0.0))[:, None], ADD_ASSEMBLY)


@torch.compiler.disable
def _cone_forward_view_batch_triton(values, pixel_indices, view_params_batch,
                                    num_rows_r, num_channels, num_recon_rows,
                                    num_recon_cols, num_slices, delta_voxel,
                                    delta_voxel_row, delta_voxel_slice,
                                    delta_det_channel, delta_det_row,
                                    det_channel_offset, det_row_offset,
                                    recon_slice_offset, magnification,
                                    source_detector_dist, use_curved_detector,
                                    det_channel_radius, det_row_radius,
                                    vox_slice_radius, slice_start=0, plan=None,
                                    accumulate_into=None, kernel_order=None):
    """This function computes the cone beam forward projection of one batch of views with
    Triton.  It replaces :func:`mbirtorch.cone_beam._cone_forward_view_batch`.

    The function has the same signature and returns the same (Vb, R, C) tensor.  ``values``
    has shape (P, L).  When L is less than num_slices, ``values`` holds the L slices that
    start at ``slice_start``.  The sum of the outputs over slice ranges that cover the volume
    is the full projection.  The function ignores ``det_row_radius`` and ``plan``.

    ``accumulate_into`` is None, or the views of this batch in a sinogram that is stored in the
    :class:`mbirtorch.projectors.KernelOrder` ``kernel_order``.  If it is given, the kernel adds
    the projection to it in place, and the function returns it.
    """
    if triton is None:
        raise RuntimeError('the Triton cone forward body was called without '
                           'triton installed; the selection in '
                           'ConeBeamModel._view_batch_bodies should have kept '
                           'the torch body (see kernel_availability).')
    angles = view_params_batch[:, 0]
    z_shifts = view_params_batch[:, 1]
    n_p, centers, w_p_c, weight_scale, pixel_mag, elevation_mag = _cone_horizontal_data(
        pixel_indices, angles, num_recon_rows, num_recon_cols, num_channels,
        delta_voxel, delta_voxel_row, delta_det_channel, det_channel_offset,
        magnification, source_detector_dist, use_curved_detector)
    m0, w_p_r, z_offset = _cone_vertical_affine(
        pixel_mag, z_shifts, num_slices, delta_voxel_slice, delta_det_row,
        det_row_offset, recon_slice_offset, num_rows_r)

    num_views, num_pixels = n_p.shape
    band_len = int(values.shape[1])
    # The kernel runs on a detector row count rounded up to a multiple of 16.  The
    # geometry functions above use the true row count.
    launch_rows = padded_kernel_width(int(num_rows_r))
    values = values.contiguous()
    contract = [t.contiguous() for t in (n_p, centers, w_p_c, weight_scale,
                                         m0, w_p_r, elevation_mag, z_offset)]
    # The output has the channel axis before the row axis.  A new output starts at zero,
    # because the kernel adds into it with atomic operations.
    if accumulate_into is None:
        out = torch.zeros((num_views, num_channels, launch_rows), dtype=_F32,
                          device=values.device)
    else:
        # This view starts at the first detector row.
        out = accumulate_into[:, :, kernel_order.first_row:]
    out_view_stride, row_stride, _ = out.stride()
    check_int32_indices(num_views, num_pixels, out_view_stride)

    block_p = _tile_size(CONE_FWD_BLOCK_P, num_pixels, CONE_FWD_MIN_TILE)
    block_r = _tile_size(CONE_FWD_BLOCK_R, launch_rows, CONE_FWD_MIN_TILE)
    inv_sdd = (0.0 if math.isinf(float(source_detector_dist))
               else 1.0 / float(source_detector_dist))
    # The kernel clamps the center slice to these bounds.  At the low bound, the highest
    # tap is slice_start - 1.  At the high bound, the lowest tap is slice_start + band_len.
    slice_radius = int(vox_slice_radius)
    k_center_lo = float(int(slice_start) - slice_radius - 1)
    k_center_hi = float(int(slice_start) + band_len + slice_radius)
    launch_key = ('fwd', values.device.index, int(det_channel_radius), slice_radius, block_p,
                  block_r, int(num_views),
                  int(num_pixels), int(num_channels), launch_rows, row_stride,
                  band_len, int(slice_start))
    first_launch = launch_key not in _COMPILED_LAUNCH_KEYS
    compile_lock = compile_serialized() if first_launch else contextlib.nullcontext()
    # The launch runs on the device of the tensors.  The device index is part of the
    # launch key.
    with torch.cuda.device(values.device), compile_lock:
        num_warps = _forward_num_warps(CONE_FWD_NUM_WARPS, block_p * block_r)
        grid, view_group = _forward_grid(num_pixels, num_views, block_p, CONE_FWD_VIEW_GROUP,
                                         num_warps)
        _cone_forward_kernel[grid](
            *contract, values, out,
            int(num_views), int(num_pixels), int(num_channels), launch_rows, row_stride,
            band_len, int(slice_start), out_view_stride,
            float(delta_voxel_slice), (int(num_slices) - 1) / 2.0, inv_sdd,
            k_center_lo, k_center_hi,
            DET_CHANNEL_RADIUS=int(det_channel_radius), VOX_SLICE_RADIUS=slice_radius,
            VIEW_GROUP=view_group, BLOCK_P=block_p, BLOCK_R=block_r,
            ADD_ASSEMBLY=_use_add_assembly(), num_warps=num_warps,
            num_stages=CONE_FWD_NUM_STAGES)
    _COMPILED_LAUNCH_KEYS.add(launch_key)
    if accumulate_into is not None:
        if launch_rows > int(num_rows_r):
            # The kernel has also added values into rows that must hold zeros.
            out[:, :, int(num_rows_r):launch_rows] = 0
        return accumulate_into
    if launch_rows == int(num_rows_r):
        return out.permute(0, 2, 1)
    # This slice removes the padded detector rows before the transpose.
    return out[:, :, :int(num_rows_r)].permute(0, 2, 1)


# maybe_compile reads this attribute and does not compile the function.
_cone_forward_view_batch_triton._mbirtorch_no_compile = True
# The projection loop reads this attribute.  The function can add into a sinogram in this order.
_cone_forward_view_batch_triton._kernel_order = _cone_kernel_order


def _cone_forward_view_batch_cost(num_pixels, band_len, args):
    """This function returns the GPU memory, in bytes, that each view uses in one batch of
    the forward kernel.  It also returns the default number of views in a batch.

    Each view uses 48 bytes per pixel for geometry arrays, as in the back kernel.  Each view
    also uses its output plane, which includes the padded detector rows.
    """
    plane_rows = padded_kernel_width(int(args['num_rows_r']))
    plane_bytes = 4 * int(args['num_channels']) * plane_rows
    return 48 * int(num_pixels) + plane_bytes, CONE_FWD_VIEW_CHUNK


_cone_forward_view_batch_triton._view_batch_cost = \
    _cone_forward_view_batch_cost


def _cone_forward_view_peak_bytes(num_pixels, band_len, args):
    """This function returns the peak memory in bytes that one view of a batch uses in the
    forward kernel.  The memory estimate uses this value.  The view batch size uses
    :func:`_cone_forward_view_batch_cost` instead.

    Each view uses 44 bytes per pixel inside ``_cone_horizontal_data``, as in
    :func:`_cone_back_view_peak_bytes`.  Each view also uses its output plane.
    """
    # With zero pixels, the cost function returns the bytes of the sinogram view alone.
    plane_bytes = _cone_forward_view_batch_cost(0, band_len, args)[0]
    return 44 * int(num_pixels) + plane_bytes


_cone_forward_view_batch_triton._view_peak_bytes = _cone_forward_view_peak_bytes
