"""This module holds hand-written Triton kernels for the parallel-beam back projection and
forward projection.

Each kernel projects one batch of views.  Each wrapper function here has the same signature as
the torch function it replaces.  The torch functions are
:func:`mbirtorch.parallel_beam._parallel_back_view_batch` and
:func:`mbirtorch.parallel_beam._parallel_forward_view_batch`.  In parallel beam, detector row r
is recon slice r.  The forward kernels compute the same sums as the torch function in another
order.  For this reason, their results agree with the torch results to float rounding, but not bit
for bit.  The module can be imported when triton is not installed.
"""

import contextlib
import os

import torch

from ._utils import KERNEL_WIDTH_MULTIPLE, padded_kernel_width
from .parallel_beam import _parallel_back_view_batch, _parallel_hfan_math
from .projectors import KernelOrder, compile_serialized
# The Triton helpers come from the cone-beam module.  All four kernels share
# _COMPILED_LAUNCH_KEYS, and every key starts with the name of its kernel.
from .triton_cone import (_COMPILED_LAUNCH_KEYS, _jit, _padded_accumulator,
                          _tap_range, _tile_size, _tl_abs, tl, triton)

_F32 = torch.float32

PARALLEL_BACK_BLOCK_P = 8
PARALLEL_BACK_BLOCK_R = 256
PARALLEL_BACK_NUM_WARPS = 4
PARALLEL_BACK_NUM_STAGES = 1
# This is the smallest tile size.  An axis shorter than this still uses a tile of this size.
PARALLEL_BACK_MIN_TILE = 8
# This is the view batch size that this kernel requests when the model's view_batch_size is
# None.  The projector may use a smaller batch to fit in memory.
PARALLEL_BACK_VIEW_CHUNK = 128

PARALLEL_FWD_BLOCK_P = 8
PARALLEL_FWD_BLOCK_R = 128
PARALLEL_FWD_NUM_WARPS = 8
PARALLEL_FWD_NUM_STAGES = 1
PARALLEL_FWD_MIN_TILE = 8
PARALLEL_FWD_VIEW_CHUNK = 128

# These constants are for the forward kernel that sorts the pixels by channel.  One program
# computes BLOCK_C channels of one view.
PARALLEL_SORTED_BLOCK_C = 16
PARALLEL_SORTED_NUM_WARPS = 1
PARALLEL_SORTED_NUM_STAGES = 1
# The keys of this dictionary are the numbers of rows that one program can compute.  Each value is
# the number of pixels that the program then reads at once, so that all threads have enough work.
PARALLEL_SORTED_BLOCK_P = {16: 16, 32: 16, 64: 16, 128: 8, 256: 1}
# This many consecutive programs compute the same channels in different views, so the L2 cache can
# serve many of their reads.
PARALLEL_SORTED_VIEW_GROUP = 8
# The sort in _pixels_by_channel needs at most this many bytes for each pixel and view, in addition
# to the bytes that _parallel_forward_view_peak_bytes counts.
PARALLEL_SORT_TEMPORARY_BYTES = 20


def sorted_forward_enabled():
    """This function returns True when the parallel forward projection uses the
    kernel that sorts the pixels by channel.  This kernel is the default.  The function
    returns False when the projection uses the kernel that loops over the
    channel taps.

    Setting ``MBIRTORCH_SORTED_FORWARD=0`` selects the kernel that loops over
    the taps.  The function reads the variable on each call.  Both kernels
    compute the same sums in a different order.
    """
    return os.environ.get('MBIRTORCH_SORTED_FORWARD', '1').strip().lower() \
        not in ('0', 'false', 'no', 'off')


def _parallel_kernel_order(num_rows, num_channels, det_row_radius):
    """This function returns the :class:`mbirtorch.projectors.KernelOrder` of the parallel-beam
    kernels.

    Detector row r is slice r, so the kernels need no rows of zeros, and the function ignores
    ``det_row_radius``.
    """
    return KernelOrder(num_rows, num_channels, row_margin=0)


@_jit
def _parallel_back_kernel(n_p_ptr, centers_ptr, w_p_c_ptr, weight_scale_ptr,
                          sino_ptr, out_ptr,
                          num_views, num_pixels, num_channels, num_band_rows,
                          sino_view_stride, row_stride,
                          DET_CHANNEL_RADIUS: tl.constexpr, COEFF_POWER: tl.constexpr,
                          ACCUMULATE: tl.constexpr,
                          BLOCK_P: tl.constexpr, BLOCK_R: tl.constexpr):
    """This function is the Triton back projection kernel.  It runs one program
    for each pair (pixel block, row block) of the output.  It computes

        out[p, r] = sum over views v, channel taps tc of
                    Wchan[v, p, tc] ** coeff_power * sino[v, c(v, p) + tc, r]

    The argument ``num_band_rows`` is the padded row count.  The kernel masks
    pixel indices beyond ``num_pixels``.  The wrapper removes the padded
    columns.  When ``ACCUMULATE`` is True, the kernel adds its result to the
    values already in ``out``.  In ``sino``, neighboring channels are
    ``row_stride`` values apart.
    """
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)     # (BLOCK_P,)
    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)     # (BLOCK_R,)
    p_mask = p_offs < num_pixels
    r_mask = r_offs < num_band_rows
    tile_mask = p_mask[:, None] & r_mask[None, :]

    acc = tl.zeros((BLOCK_P, BLOCK_R), dtype=tl.float32)
    for v in range(num_views):
        # These offsets need 64-bit integers, because one batch can hold more than 2**31 values.
        pix_base = v.to(tl.int64) * num_pixels + p_offs
        n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
        centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
        # These are scalars for each view.  In parallel beam, the projected
        # width of a voxel depends only on the view angle.
        w_p_c = tl.load(w_p_c_ptr + v)
        weight_scale = tl.load(weight_scale_ptr + v)
        clip = tl.minimum(w_p_c, 1.0)
        sino_view_ptr = sino_ptr + v.to(tl.int64) * sino_view_stride
        n_dist = n_p - centers.to(tl.float32)

        for tc in _tap_range(-DET_CHANNEL_RADIUS, DET_CHANNEL_RADIUS + 1):
            w_chan = tl.maximum((w_p_c + 1.0) / 2.0 - _tl_abs(n_dist - tc), 0.0)
            w_chan = tl.minimum(w_chan, clip) * weight_scale
            # The load mask skips channels outside the detector and channels with
            # zero weight.  A negative index is a large number as an unsigned
            # integer, so one comparison tests both ends of the detector.
            n_tap = centers + tc
            live = (n_tap.to(tl.uint32) < num_channels) & (w_chan > 0.0)
            if COEFF_POWER == 2:
                w_chan = w_chan * w_chan
            # The views are channel major.  As a result, the row axis is
            # contiguous, and each tile reads memory with unit stride.
            row_ptr = sino_view_ptr + n_tap.to(tl.int64) * row_stride
            vals = tl.load(row_ptr[:, None] + r_offs[None, :],
                           mask=tile_mask & live[:, None], other=0.0)
            acc = acc + w_chan[:, None] * vals

    out_ptrs = (out_ptr + p_offs.to(tl.int64)[:, None] * num_band_rows
                + r_offs[None, :])
    if ACCUMULATE:
        # This float32 sum equals torch's add_ of the stored array and this result.
        acc = tl.load(out_ptrs, mask=tile_mask, other=0.0) + acc
    tl.store(out_ptrs, acc, mask=tile_mask)


@torch.compiler.disable
def _parallel_back_view_batch_triton(sino_batch, pixel_indices,
                                     view_params_batch, num_rows, num_cols,
                                     num_channels, delta_det_channel,
                                     det_channel_offset, delta_voxel,
                                     delta_voxel_row, det_channel_radius,
                                     det_row_radius, vox_slice_radius,
                                     coeff_power=1, slice_start=0,
                                     band_slices=None, plan=None,
                                     accumulate_into=None, kernel_order=None):
    """This function computes the parallel-beam back projection of one batch of
    views with a Triton kernel.  It replaces
    :func:`mbirtorch.parallel_beam._parallel_back_view_batch`.

    The function has the same signature and returns the same (P, rows) array.
    Each call allocates a new output array, so the caller may add to it in
    place.  The function is never compiled by torch.compile.  The arguments
    ``slice_start`` and ``band_slices`` must keep their defaults if
    ``kernel_order`` is None, because the sinogram rows then already select the
    slices.  The function ignores ``det_row_radius``, ``vox_slice_radius``, and
    ``plan``.

    ``accumulate_into`` is None or the output of an earlier call with the same
    pixels and rows.  If it is given, the function adds this batch to it in
    place and returns it.

    ``kernel_order`` is None, or the :class:`mbirtorch.projectors.KernelOrder` in
    which ``sino_batch`` is stored with all detector rows.  If it is given, the
    kernel reads ``sino_batch`` without a copy.
    """
    if triton is None:
        raise RuntimeError('the Triton parallel back body was called without '
                           'triton installed; the selection in '
                           'ParallelBeamModel._view_batch_bodies should have '
                           'kept the torch body (see kernel_availability).')
    if kernel_order is None:
        assert slice_start == 0 and band_slices is None
        num_band_rows = int(sino_batch.shape[1])
    else:
        num_band_rows = kernel_order.num_rows if band_slices is None else int(band_slices)
    # The kernel supports only the powers 1 and 2.
    if coeff_power not in (1, 2):
        if kernel_order is not None:
            sino_batch = kernel_order.usual_view(sino_batch)[
                :, slice_start:slice_start + num_band_rows]
        block = _parallel_back_view_batch(
            sino_batch, pixel_indices, view_params_batch, num_rows, num_cols,
            num_channels, delta_det_channel, det_channel_offset, delta_voxel,
            delta_voxel_row, det_channel_radius, det_row_radius,
            vox_slice_radius, coeff_power=coeff_power, plan=plan)
        return block if accumulate_into is None else accumulate_into.add_(block)

    n_p, centers, w_p_c, weight_scale = _parallel_hfan_math(
        pixel_indices, view_params_batch, num_rows, num_cols, num_channels,
        delta_det_channel, det_channel_offset, delta_voxel, delta_voxel_row)

    num_views, num_pixels = n_p.shape
    if kernel_order is None:
        kernel_order = _parallel_kernel_order(num_band_rows, num_channels, det_row_radius)
        sino_batch = kernel_order.stored_copy(sino_batch)
    # The kernel is launched with a first row and a row count that are multiples of 16.  It
    # therefore also computes some slices before and after the slices of this call.
    first_row = kernel_order.first_row + int(slice_start)
    rows_before = first_row % KERNEL_WIDTH_MULTIPLE
    launch_rows = padded_kernel_width(rows_before + num_band_rows)
    sino_t = sino_batch[:, :, first_row - rows_before:]
    sino_view_stride, row_stride, _ = sino_t.stride()
    contract = [t.contiguous() for t in (n_p, centers)]
    # The reshape converts these arrays to one scalar per view.  It fails if
    # they do not have one value per view.
    contract += [t.reshape(num_views).contiguous()
                 for t in (w_p_c, weight_scale)]
    target = (None if accumulate_into is None else _padded_accumulator(
        accumulate_into, num_pixels, num_band_rows, launch_rows, sino_batch.device,
        first_column=rows_before))
    out = target if target is not None else torch.empty(
        (num_pixels, launch_rows), dtype=_F32, device=sino_batch.device)

    block_p = _tile_size(PARALLEL_BACK_BLOCK_P, num_pixels,
                         PARALLEL_BACK_MIN_TILE)
    block_r = _tile_size(PARALLEL_BACK_BLOCK_R, launch_rows,
                         PARALLEL_BACK_MIN_TILE)
    grid = (-(-num_pixels // block_p), -(-launch_rows // block_r))
    launch_key = ('pback', sino_batch.device.index, int(det_channel_radius),
                  int(coeff_power), target is not None, block_p, block_r,
                  int(num_views), int(num_pixels), int(num_channels),
                  launch_rows, row_stride)
    first_launch = launch_key not in _COMPILED_LAUNCH_KEYS
    compile_lock = compile_serialized() if first_launch else contextlib.nullcontext()
    # The kernel runs on the device of the tensors.  The device index is part
    # of the launch key.
    with torch.cuda.device(sino_batch.device), compile_lock:
        _parallel_back_kernel[grid](
            *contract, sino_t, out,
            int(num_views), int(num_pixels), int(num_channels), launch_rows,
            sino_view_stride, row_stride,
            DET_CHANNEL_RADIUS=int(det_channel_radius), COEFF_POWER=int(coeff_power),
            ACCUMULATE=target is not None,
            BLOCK_P=block_p, BLOCK_R=block_r,
            num_warps=PARALLEL_BACK_NUM_WARPS,
            num_stages=PARALLEL_BACK_NUM_STAGES)
    _COMPILED_LAUNCH_KEYS.add(launch_key)
    if target is not None:
        return accumulate_into
    # The columns of other slices are removed.  The result is a strided view, and each
    # of its rows is contiguous.
    block = out[:, rows_before:rows_before + num_band_rows]
    # An accumulate_into without the layout of a kernel output receives the new result here.
    return block if accumulate_into is None else accumulate_into.add_(block)


# The function maybe_compile reads this attribute and does not compile this function.
_parallel_back_view_batch_triton._mbirtorch_no_compile = True
# The projection loop reads this attribute and passes its running sum as accumulate_into.
_parallel_back_view_batch_triton._adds_into_output = True
# The projection loop reads this attribute.  The function accepts a sinogram in this order.
_parallel_back_view_batch_triton._kernel_order = _parallel_kernel_order


def _parallel_back_view_batch_cost(num_pixels, band_rows, args):
    """This function returns two values for the back projection kernel.  The
    first value is the memory in bytes that one view of a batch uses.  The
    second value is the view batch size that this kernel requests.

    The projector reads this function through the ``_view_batch_cost``
    attribute.  Each view uses 16 bytes per pixel for the arrays from
    ``_parallel_hfan_math``.  Each view also uses a channel major copy of its
    sinogram view with the padded row count.
    """
    plane_bytes = (4 * int(args['num_channels'])
                   * padded_kernel_width(band_rows))
    return 16 * int(num_pixels) + plane_bytes, PARALLEL_BACK_VIEW_CHUNK


_parallel_back_view_batch_triton._view_batch_cost = \
    _parallel_back_view_batch_cost


def _parallel_back_view_peak_bytes(num_pixels, band_rows, args):
    """This function returns the peak memory in bytes that one view of a batch uses in the
    back projection kernel.  The memory estimate uses this value.  The view batch size uses
    :func:`_parallel_back_view_batch_cost` instead.

    At its peak, ``_parallel_hfan_math`` holds five arrays with one 4 byte entry for
    each view and pixel.  Each view therefore uses 20 bytes per pixel.  Each view also uses
    its copy of the sinogram view.
    """
    # With zero pixels, the cost function returns the bytes of the sinogram view alone.
    plane_bytes = _parallel_back_view_batch_cost(0, band_rows, args)[0]
    return 20 * int(num_pixels) + plane_bytes


_parallel_back_view_batch_triton._view_peak_bytes = _parallel_back_view_peak_bytes


@_jit
def _parallel_forward_kernel(n_p_ptr, centers_ptr, w_p_c_ptr,
                             weight_scale_ptr, values_ptr, out_ptr,
                             num_pixels, num_channels, num_cols,
                             out_view_stride,
                             DET_CHANNEL_RADIUS: tl.constexpr, BLOCK_P: tl.constexpr,
                             BLOCK_R: tl.constexpr):
    """This function is the Triton forward projection kernel that loops over
    the channel taps.  It runs one program for each triple (pixel block,
    column block, view) of the sinogram.  It computes

        out[v, c, r] += sum over pixels p, channel taps tc of
                        Wchan[v, p, tc] * values[p, r]

    The output is channel major, with shape (Vb, C, R).  The argument ``num_cols``
    is the padded column count.  The kernel masks pixel indices beyond
    ``num_pixels``.
    """
    p_offs = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)     # (BLOCK_P,)
    r_offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)     # (BLOCK_R,)
    v = tl.program_id(2)
    p_mask = p_offs < num_pixels
    r_mask = r_offs < num_cols
    tile_mask = p_mask[:, None] & r_mask[None, :]

    pix_base = v.to(tl.int64) * num_pixels + p_offs
    n_p = tl.load(n_p_ptr + pix_base, mask=p_mask, other=0.0)
    centers = tl.load(centers_ptr + pix_base, mask=p_mask, other=0)
    # These are scalars for each view.
    w_p_c = tl.load(w_p_c_ptr + v)
    weight_scale = tl.load(weight_scale_ptr + v)
    clip = tl.minimum(w_p_c, 1.0)

    # The kernel reads the voxel values once and keeps them in registers for all taps.
    vals = tl.load(values_ptr + p_offs.to(tl.int64)[:, None] * num_cols
                   + r_offs[None, :], mask=tile_mask, other=0.0)

    out_view_ptr = out_ptr + v.to(tl.int64) * out_view_stride
    for tc in _tap_range(0, 2 * DET_CHANNEL_RADIUS + 1):
        # The weights use the same trapezoid formula as the back projection.  The
        # mask excludes taps outside the detector, so no atomic add occurs for them.
        n_tap = centers + (tc - DET_CHANNEL_RADIUS)
        w_chan = tl.maximum((w_p_c + 1.0) / 2.0
                            - _tl_abs(n_p - n_tap.to(tl.float32)), 0.0)
        w_chan = tl.minimum(w_chan, clip) * weight_scale
        n_chan = tl.minimum(tl.maximum(n_tap, 0), num_channels - 1)
        out_ptrs = (out_view_ptr + n_chan.to(tl.int64)[:, None] * num_cols
                    + r_offs[None, :])
        # Relaxed ordering is enough, because no program reads the output while the kernel runs.
        # The default ordering, acq_rel, also orders each add against the other memory accesses.
        tl.atomic_add(out_ptrs, w_chan[:, None] * vals, sem="relaxed",
                      mask=tile_mask & ((n_tap >= 0)
                                        & (n_tap < num_channels))[:, None])


@_jit
def _add_to_channels(sums, vals, distances, w_p_c, DET_CHANNEL_RADIUS: tl.constexpr):
    """This function adds the voxels of several pixels to the sums of neighboring channels.

    ``sums`` is a tuple with one tensor for each channel from ``center - DET_CHANNEL_RADIUS`` to
    ``center + DET_CHANNEL_RADIUS``.  ``vals`` has the shape (pixels, rows).  ``distances`` holds
    the position of each pixel minus ``center``.  The function returns the new tuple.
    """
    clip = tl.minimum(w_p_c, 1.0)
    new_sums = ()
    for tc in _tap_range(0, 2 * DET_CHANNEL_RADIUS + 1):
        # The weights use the same trapezoid formula as the back projection.
        w_chan = tl.maximum((w_p_c + 1.0) / 2.0
                            - _tl_abs(distances - (tc - DET_CHANNEL_RADIUS)), 0.0)
        new_sums = new_sums + (sums[tc]
                               + tl.sum(tl.minimum(w_chan, clip)[:, None] * vals, axis=0),)
    return new_sums


@_jit
def _parallel_forward_sorted_kernel(n_p_ptr, w_p_c_ptr, weight_scale_ptr, order_ptr, first_ptr,
                                    values_ptr, out_ptr, num_views, num_pixels, num_channels,
                                    num_cols,
                                    DET_CHANNEL_RADIUS: tl.constexpr, VIEW_GROUP: tl.constexpr,
                                    BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr,
                                    BLOCK_P: tl.constexpr, ADD: tl.constexpr):
    """This function is the Triton forward projection kernel that sorts the pixels by channel.

    One program computes ``BLOCK_R`` rows of ``BLOCK_C`` neighboring channels in one view.  No
    other program writes these values, so the kernel needs no atomic additions.  The program goes
    through the pixels in the order of the channel of their center, and it reads ``BLOCK_P`` pixels
    at once.  It writes a channel after the last pixel that projects to this channel.

    If ``ADD`` is True, the kernel adds the projection to the values in the output.  Otherwise, it
    replaces these values, so the output needs no zeros.

    ``order_ptr`` and ``first_ptr`` point to the two arrays from :func:`_pixels_by_channel`.  The
    output is channel major, with shape (Vb, C, R).  The argument ``num_cols`` is the padded column
    count.
    """
    view = tl.program_id(1) * VIEW_GROUP + tl.program_id(0) % VIEW_GROUP
    first_channel = tl.program_id(0) // VIEW_GROUP * BLOCK_C
    end_channel = tl.minimum(first_channel + BLOCK_C, num_channels)
    first_center = first_channel - DET_CHANNEL_RADIUS
    # The last group can have fewer views.  A program without a view has an empty loop, and it uses
    # the pointers of the last view.
    end_center = tl.where(view < num_views, end_channel + DET_CHANNEL_RADIUS, first_center)
    v = tl.minimum(view, num_views - 1).to(tl.int64)
    r_offs = tl.program_id(2) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < num_cols

    n_p_view_ptr = n_p_ptr + v * num_pixels
    order_view_ptr = order_ptr + v * num_pixels
    # Entry c of this array is the position of the first pixel whose center is at least channel c.
    first_view_ptr = (first_ptr + v * (num_channels + 2 * DET_CHANNEL_RADIUS + 1)
                      + DET_CHANNEL_RADIUS)
    out_view_ptr = out_ptr + v * num_channels * num_cols
    # These are scalars for each view.
    w_p_c = tl.load(w_p_c_ptr + v)
    weight_scale = tl.load(weight_scale_ptr + v)

    zeros = tl.zeros((BLOCK_R,), dtype=tl.float32)
    sums = (zeros,) * (2 * DET_CHANNEL_RADIUS + 1)
    for center in range(first_center, end_center):
        end = tl.load(first_view_ptr + center + 1)
        for position in range(tl.load(first_view_ptr + center), end, BLOCK_P):
            positions = position + tl.arange(0, BLOCK_P)
            p_mask = positions < end
            p = tl.load(order_view_ptr + positions, mask=p_mask, other=0)
            vals = tl.load(values_ptr + p.to(tl.int64)[:, None] * num_cols + r_offs[None, :],
                           mask=p_mask[:, None] & r_mask[None, :], other=0.0)
            sums = _add_to_channels(sums, vals, tl.load(n_p_view_ptr + p) - center, w_p_c,
                                    DET_CHANNEL_RADIUS)
        # The later pixels do not project to this channel, so its sum is complete.
        channel = center - DET_CHANNEL_RADIUS
        out_ptrs = out_view_ptr + channel * num_cols + r_offs
        mask = r_mask & (channel >= first_channel)
        rows = weight_scale * sums[0]
        if ADD:
            rows += tl.load(out_ptrs, mask=mask, other=0.0)
        tl.store(out_ptrs, rows, mask=mask)
        sums = sums[1:] + (zeros,)


def _pixels_by_channel(centers, num_channels, det_channel_radius):
    """This function sorts the pixels of each view by the channel of their center.

    ``centers`` has the shape (views, pixels).  The function returns two int32 arrays.  The first
    array has the same shape, and it holds the pixels of each view in the new order.  The second
    array has the shape (views, ``num_channels + 2 * det_channel_radius + 1``).  Its entry
    ``c + det_channel_radius`` is the position of the first pixel whose center is at least ``c``.
    """
    # The pixels with a center below -det_channel_radius or above the last bound do not project to
    # the detector.
    last_bound = int(num_channels) + int(det_channel_radius)
    # The sort is faster for 16-bit integers.
    dtype = torch.int16 if last_bound <= torch.iinfo(torch.int16).max else torch.int32
    channels = centers.clamp(-int(det_channel_radius) - 1, last_bound).to(dtype)
    channels, order = torch.sort(channels, dim=1, stable=True)
    bounds = torch.arange(-int(det_channel_radius), last_bound + 1, dtype=dtype,
                          device=centers.device)
    first = torch.searchsorted(channels, bounds.expand(len(centers), -1).contiguous(),
                               out_int32=True)
    return order.to(torch.int32), first


@torch.compiler.disable
def _parallel_forward_view_batch_triton(values, pixel_indices,
                                        view_params_batch, num_rows, num_cols,
                                        num_channels, delta_det_channel,
                                        det_channel_offset, delta_voxel,
                                        delta_voxel_row, det_channel_radius,
                                        det_row_radius, vox_slice_radius,
                                        slice_start=0, plan=None,
                                        accumulate_into=None, kernel_order=None,
                                        replace=False):
    """This function computes the parallel-beam forward projection of one batch
    of views with a Triton kernel.  It replaces
    :func:`mbirtorch.parallel_beam._parallel_forward_view_batch`.

    The function has the same signature and returns the same (Vb, rows, C)
    array.  The argument ``values`` has shape (P, cols), where cols is the
    number of detector rows that this call produces.  The argument
    ``slice_start`` must be 0, because each slice maps to one detector row.
    The function ignores ``det_row_radius``, ``vox_slice_radius``, and ``plan``.

    ``accumulate_into`` is None, or the views of this batch in a sinogram that is
    stored in the :class:`mbirtorch.projectors.KernelOrder` ``kernel_order``.  If it
    is given, the kernel adds the projection to it in place, and the function
    returns it.  ``values`` must then have one column for every detector row.

    If ``replace`` is True, the function replaces the values in ``accumulate_into``
    and does not add to them.
    """
    if triton is None:
        raise RuntimeError('the Triton parallel forward body was called '
                           'without triton installed; the selection in '
                           'ParallelBeamModel._view_batch_bodies should have '
                           'kept the torch body (see kernel_availability).')
    assert slice_start == 0
    n_p, centers, w_p_c, weight_scale = _parallel_hfan_math(
        pixel_indices, view_params_batch, num_rows, num_cols, num_channels,
        delta_det_channel, det_channel_offset, delta_voxel, delta_voxel_row)

    num_views, num_pixels = n_p.shape
    num_value_cols = int(values.shape[1])
    # The kernel is launched with the column count rounded up to a multiple of 16.
    # Every use of the column count below uses this padded value.
    launch_cols = padded_kernel_width(num_value_cols)
    if launch_cols == num_value_cols:
        values = values.contiguous()
    else:
        # A padded column would read past the last real column.  For this reason,
        # the copy has the padded width, with zeros in the extra columns.
        padded_values = torch.empty((int(values.shape[0]), launch_cols),
                                    dtype=values.dtype, device=values.device)
        padded_values[:, :num_value_cols] = values
        padded_values[:, num_value_cols:] = 0.0
        values = padded_values
    if accumulate_into is not None:
        # The columns of the kernel are the stored rows.  The stored rows after the last detector
        # row stay zero, because the extra columns of ``values`` are zero.
        assert kernel_order.first_row == 0
        assert tuple(accumulate_into.shape) == (num_views, num_channels, launch_cols)
    if sorted_forward_enabled():
        radius = int(det_channel_radius)
        order, first = _pixels_by_channel(centers, num_channels, radius)
        # The kernel writes every value, so a new output needs no zeros.
        add = accumulate_into is not None and not replace
        out = accumulate_into
        if out is None:
            out = torch.empty((num_views, num_channels, launch_cols), dtype=_F32,
                              device=values.device)
        block_r = _tile_size(max(PARALLEL_SORTED_BLOCK_P), launch_cols,
                             min(PARALLEL_SORTED_BLOCK_P))
        block_p = PARALLEL_SORTED_BLOCK_P[block_r]
        grid = (PARALLEL_SORTED_VIEW_GROUP * -(-int(num_channels) // PARALLEL_SORTED_BLOCK_C),
                -(-num_views // PARALLEL_SORTED_VIEW_GROUP), -(-launch_cols // block_r))
        launch_key = ('pfwd_sorted', values.device.index, radius, add, block_r, int(num_views),
                      int(num_pixels), int(num_channels), launch_cols)
        first_launch = launch_key not in _COMPILED_LAUNCH_KEYS
        compile_lock = (compile_serialized() if first_launch
                        else contextlib.nullcontext())
        with torch.cuda.device(values.device), compile_lock:
            _parallel_forward_sorted_kernel[grid](
                n_p.contiguous(), w_p_c.reshape(num_views).contiguous(),
                weight_scale.reshape(num_views).contiguous(), order, first, values, out,
                int(num_views), int(num_pixels), int(num_channels), launch_cols,
                DET_CHANNEL_RADIUS=radius, VIEW_GROUP=PARALLEL_SORTED_VIEW_GROUP,
                BLOCK_C=PARALLEL_SORTED_BLOCK_C, BLOCK_R=block_r, BLOCK_P=block_p, ADD=add,
                num_warps=PARALLEL_SORTED_NUM_WARPS,
                num_stages=PARALLEL_SORTED_NUM_STAGES)
        _COMPILED_LAUNCH_KEYS.add(launch_key)
        if accumulate_into is not None:
            return out
        if launch_cols == num_value_cols:
            return out.permute(0, 2, 1)
        return out[:, :, :num_value_cols].permute(0, 2, 1)

    contract = [t.contiguous() for t in (n_p, centers)]
    # The reshape converts these arrays to one scalar per view.  It fails if
    # they do not have one value per view.
    contract += [t.reshape(num_views).contiguous()
                 for t in (w_p_c, weight_scale)]
    # The output is channel major.  A new output starts at zero, because the atomic adds
    # accumulate into it.
    out = accumulate_into
    if out is None:
        out = torch.zeros((num_views, num_channels, launch_cols), dtype=_F32,
                          device=values.device)
    elif replace:
        out.zero_()

    block_p = _tile_size(PARALLEL_FWD_BLOCK_P, num_pixels,
                         PARALLEL_FWD_MIN_TILE)
    block_r = _tile_size(PARALLEL_FWD_BLOCK_R, launch_cols,
                         PARALLEL_FWD_MIN_TILE)
    grid = (-(-num_pixels // block_p), -(-launch_cols // block_r),
            num_views)
    launch_key = ('pfwd', values.device.index, int(det_channel_radius), block_p,
                  block_r, int(num_views),
                  int(num_pixels), int(num_channels), launch_cols)
    first_launch = launch_key not in _COMPILED_LAUNCH_KEYS
    compile_lock = compile_serialized() if first_launch else contextlib.nullcontext()
    # The kernel runs on the device of the tensors.  The device index is part
    # of the launch key.
    with torch.cuda.device(values.device), compile_lock:
        _parallel_forward_kernel[grid](
            *contract, values, out,
            int(num_pixels), int(num_channels), launch_cols,
            int(num_channels) * launch_cols,
            DET_CHANNEL_RADIUS=int(det_channel_radius), BLOCK_P=block_p, BLOCK_R=block_r,
            num_warps=PARALLEL_FWD_NUM_WARPS,
            num_stages=PARALLEL_FWD_NUM_STAGES)
    _COMPILED_LAUNCH_KEYS.add(launch_key)
    if accumulate_into is not None:
        return out
    if launch_cols == num_value_cols:
        return out.permute(0, 2, 1)
    # The extra columns are removed before the transpose.
    return out[:, :, :num_value_cols].permute(0, 2, 1)


# The function maybe_compile reads this attribute and does not compile this function.
_parallel_forward_view_batch_triton._mbirtorch_no_compile = True
# The projection loop reads this attribute.  The function can add into a sinogram in this order.
_parallel_forward_view_batch_triton._kernel_order = _parallel_kernel_order
# The projection loop reads this attribute.  The function has the argument ``replace``.
_parallel_forward_view_batch_triton._can_replace = True


def _parallel_forward_view_batch_cost(num_pixels, num_value_cols, args):
    """This function returns two values for the forward projection kernel.  The
    first value is the memory in bytes that one view of a batch uses.  The
    second value is the view batch size that this kernel requests.

    Each view uses 16 bytes per pixel for the arrays from
    ``_parallel_hfan_math``.  Each view also uses its output sinogram view with
    the padded column count.  For the kernel that sorts the pixels, the
    function counts 20 more bytes per pixel in each view.
    """
    plane_bytes = (4 * int(args['num_channels'])
                   * padded_kernel_width(num_value_cols))
    per_view = 16 * int(num_pixels) + plane_bytes
    if sorted_forward_enabled():
        per_view += 20 * int(num_pixels)
    return per_view, PARALLEL_FWD_VIEW_CHUNK


_parallel_forward_view_batch_triton._view_batch_cost = \
    _parallel_forward_view_batch_cost


def _parallel_forward_view_peak_bytes(num_pixels, num_value_cols, args):
    """This function returns the peak memory in bytes that one view of a batch uses in the
    forward projection kernel.  The memory estimate uses this value.  The view batch size uses
    :func:`_parallel_forward_view_batch_cost` instead.

    For the kernel that sorts the pixels, the function counts 28 bytes per pixel in each view.  This
    number leaves out the arrays that :func:`_parallel_forward_temporary_bytes` counts.  The kernel
    that loops over the channel taps peaks at 20 bytes per pixel inside ``_parallel_hfan_math``.
    Each view also uses its output sinogram view.
    """
    pixel_bytes = 28 if sorted_forward_enabled() else 20
    # With zero pixels, the cost function returns the bytes of the sinogram view alone.
    plane_bytes = _parallel_forward_view_batch_cost(0, num_value_cols, args)[0]
    return pixel_bytes * int(num_pixels) + plane_bytes


_parallel_forward_view_batch_triton._view_peak_bytes = \
    _parallel_forward_view_peak_bytes


def _parallel_forward_temporary_bytes(num_pixels, num_value_cols, num_views):
    """This function returns the bytes of the temporary arrays that
    :func:`_parallel_forward_view_peak_bytes` leaves out.  The memory estimate for one GPU adds them.

    The arrays are the temporary memory of the sort and the padded copy of the voxel values.  The
    kernel makes this copy if the number of columns is not a multiple of 16.
    """
    sort_bytes = PARALLEL_SORT_TEMPORARY_BYTES * num_views if sorted_forward_enabled() else 0
    padded_cols = padded_kernel_width(num_value_cols)
    copy_bytes = 0 if padded_cols == num_value_cols else 4 * padded_cols
    return (sort_bytes + copy_bytes) * int(num_pixels)


_parallel_forward_view_batch_triton._temporary_bytes = _parallel_forward_temporary_bytes
