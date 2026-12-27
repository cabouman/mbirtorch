"""Value gates for the Triton parallel-beam kernels (the parallel back and
forward bodies).

The cone battery's shape, applied to the degenerate geometry.  Each kernel is
an alternative view-batch BODY, so every gate here compares it against the
torch body it replaces at the same inputs: parity across geometry variants
that move the hfan contract (the projected footprint, the tap radius, the
detector offset) at every coefficient power the body takes, the adjointness
pairings -- kernel against the OTHER direction's torch body, and the two
kernels against each other -- and the poison-the-padding class (a pixel count that is not a multiple of the kernel's
pixel tile, where the padded lanes must contribute exactly nothing).

One more class sits beside those.  Each wrapper rounds its width argument up
to a multiple of 16 before the launch -- the back's sinogram row count, the
forward's value column count -- and pads the input it reads with zeros to
match, so a width that is not a multiple has extra columns that the wrapper
then slices off.  Those tests read the values and the returned view's stride,
which is the width the wrapper really allocated.

One thing differs from the cone battery, because the vertical fan is gone:
there is no rounding carve-out to absorb -- no atan2-vs-sqrt divisor, no round-vs-floor
tie -- so these kernels differ from their bodies by float summation order
alone.  The tolerances stay at the design's figures (rel 1e-5 on the gradient
path, 1e-4 at coeff_power 2) because what a value gate must catch is a
miscompile, not a ULP.

The forward kernel that loops over the taps scatters with float atomics, so its
sums are reordered from launch to launch and it is not bit-reproducible; 1e-5
covers that too.  The forward kernel that sorts the pixels, which is the
default, uses no atomics and gives the same bits in every launch.

Every test here launches a kernel, so every one of them needs CUDA and skips
without it.
"""

import numpy as np
import pytest
import torch

import mbirtorch
from mbirtorch._utils import padded_kernel_width
from mbirtorch.parallel_beam import (_parallel_back_view_batch,
                                     _parallel_forward_view_batch)
from mbirtorch.triton_parallel import (PARALLEL_BACK_BLOCK_P,
                                       PARALLEL_BACK_BLOCK_R,
                                       PARALLEL_FWD_BLOCK_P,
                                       PARALLEL_FWD_BLOCK_R,
                                       PARALLEL_SORTED_BLOCK_C,
                                       PARALLEL_SORTED_BLOCK_P,
                                       PARALLEL_SORTED_VIEW_GROUP,
                                       _parallel_back_view_batch_triton,
                                       _parallel_forward_view_batch_triton,
                                       _parallel_kernel_order)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the hand-written Triton kernels need a CUDA device")

# One program of the sorted forward kernel computes at most this many rows.
LARGEST_PROGRAM_ROWS = max(PARALLEL_SORTED_BLOCK_P)

# The three contract variants the parity tests sweep.  They are not cosmetic:
# voxel_row_aspect widens the projected footprint enough to raise det_channel_radius
# from 1 to 2 (a longer tap loop, and W_p_c > 1 so the min(1, W_p_c) clip
# binds), and det_channel_offset shifts n_p off the channel grid so the tap
# centers and their trapezoid weights all move.
VARIANTS = {"square": {},
            "wide_voxel": {"row_aspect": 3.0},
            "det_offset": {"det_offset": 0.7}}


def _parallel_model(shape=(6, 12, 12), row_aspect=1.0, det_offset=0.0,
                    device="cuda", compile_mode="off"):
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    model = mbirtorch.ParallelBeamModel(shape, angles, 
                                        compile_mode=compile_mode)
    model.configure_devices(devices=[device])
    model.set_params(no_warning=True, verbose=0)
    if row_aspect != 1.0 or det_offset != 0.0:
        model.set_params(no_warning=True, voxel_row_aspect=row_aspect,
                         det_channel_offset=det_offset)
        model.auto_set_recon_geometry(no_warning=True)
    return model


def _body_inputs(model, num_pixels=None, seed=0):
    """(sinogram, pixel_indices, view_params, body kwargs) for ONE view batch
    covering every view -- the shape the driver hands a body."""
    device = model.torch_device
    recon_shape = model.get_params('recon_shape')
    pixel_indices = torch.as_tensor(mbirtorch.gen_full_indices(recon_shape),
                                    dtype=torch.int64, device=device)
    if num_pixels is not None:
        pixel_indices = pixel_indices[:num_pixels]
    # A private generator: the seeded recon gates read the global streams.
    generator = torch.Generator().manual_seed(seed)
    sinogram = torch.rand(tuple(model.get_params('sinogram_shape')),
                          generator=generator).to(device)
    view_params = torch.as_tensor(model.get_params('angles'),
                                  dtype=torch.float32, device=device)
    return sinogram, pixel_indices, view_params, model._view_batch_args()


def _voxel_values(model, pixel_indices, seed=3, num_cols=None):
    """(P, cols) voxel cylinders -- the shape the driver hands a forward
    body."""
    if num_cols is None:
        num_cols = int(model.get_params('recon_shape')[2])
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((int(pixel_indices.shape[0]), num_cols),
                      generator=generator).to(model.torch_device)


def _rel_max(out, ref):
    # An identically zero reference would make every relative reading a free
    # pass, so the ruler is checked before it is used.
    scale = float(ref.abs().max())
    assert scale > 0.0, "the reference output is identically zero"
    return float((out - ref).abs().max()) / scale


@requires_cuda
@pytest.mark.parametrize("variant,coeff_power,tol",
                         [(v, 1, 1e-5) for v in VARIANTS] + [("square", 2, 1e-4)])
def test_parallel_back_kernel_parity(variant, coeff_power, tol):
    model = _parallel_model(**VARIANTS[variant])
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _parallel_back_view_batch(sinogram, pixel_indices, view_params,
                                          coeff_power=coeff_power, **args)
    kernel_out = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                                  view_params,
                                                  coeff_power=coeff_power,
                                                  **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    rel = _rel_max(kernel_out, reference)
    print(f"parallel back triton parity ({variant}, "
          f"coeff_power={coeff_power}, "
          f"det_channel_radius={args['det_channel_radius']}): "
          f"rel_max = {rel:.2e}")
    assert rel <= tol


@requires_cuda
@pytest.mark.parametrize("direction", ["back", "forward"])
@pytest.mark.parametrize("band", [5, 16])
def test_parallel_kernel_pads_the_width_argument_to_a_multiple_of_16(
        direction, band):
    """Each wrapper launches its width argument rounded up to a multiple of 16.

    The back kernel's width argument is its SINOGRAM ROW count and the
    forward kernel's is its VALUE COLUMN count; in both directions that width
    is the launch's vector axis and the returned view's row stride.  A
    rounded-up launch would read past the last real row (or column), so each
    wrapper copies its input into a zero-padded array of the launched width,
    and a zero row or column contributes exactly zero.  The values must be
    the torch body's at the design's 1e-5 gate either way, and the returned
    view's stride must be the width the wrapper really allocated.

    A 32-row sinogram and a 32-column value array make both cases reachable:
    bands of 16 and 32 need no padding, and bands of 5 and 12 do.  The back
    case also compares each banded call against the unbanded call over the
    same rows, so the rows the rounding added changed nothing.
    """
    model = _parallel_model(shape=(6, 32, 20))
    if direction == "back":
        sinogram, pixel_indices, view_params, args = _body_inputs(model)
        num_rows = int(sinogram.shape[1])
        assert num_rows == 32
        unbanded = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                                    view_params, **args)
        for row_start in range(0, num_rows, band):
            rows_band = sinogram[:, row_start:row_start + band]
            rows = int(rows_band.shape[1])
            kernel_out = _parallel_back_view_batch_triton(rows_band,
                                                          pixel_indices,
                                                          view_params, **args)
            reference = _parallel_back_view_batch(rows_band, pixel_indices,
                                                  view_params, **args)
            assert kernel_out.shape == reference.shape
            assert bool(kernel_out.isfinite().all())
            assert _rel_max(kernel_out, reference) <= 1e-5
            window = unbanded[:, row_start:row_start + rows]
            assert _rel_max(kernel_out, window) <= 1e-6
            padded = padded_kernel_width(rows)
            assert kernel_out.stride(0) == padded, (rows, padded)
            assert kernel_out.is_contiguous() == (padded == rows)
        return

    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    num_cols = int(values.shape[1])
    assert num_cols == 32
    for col_start in range(0, num_cols, band):
        cols_band = values[:, col_start:col_start + band]
        cols = int(cols_band.shape[1])
        kernel_out = _parallel_forward_view_batch_triton(cols_band,
                                                         pixel_indices,
                                                         view_params, **args)
        reference = _parallel_forward_view_batch(cols_band, pixel_indices,
                                                 view_params, **args)
        assert kernel_out.shape == reference.shape
        assert bool(kernel_out.isfinite().all())
        assert _rel_max(kernel_out, reference) <= 1e-5
        # The transpose puts the channel-major row stride last.
        assert kernel_out.stride(2) == padded_kernel_width(cols), cols


@requires_cuda
@pytest.mark.parametrize("coeff_power,tol", [(1, 1e-5), (2, 1e-4)])
def test_parallel_back_kernel_outside_detector_channels(coeff_power, tol):
    # The volume is twice as wide as the detector.  The kernel must skip the channels that
    # do not exist on either side of the detector.
    model = _parallel_model()
    num_rows, num_cols, num_slices = model.get_params('recon_shape')
    model.set_params(no_warning=True,
                     recon_shape=(2 * num_rows, 2 * num_cols, num_slices))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _parallel_back_view_batch(sinogram, pixel_indices, view_params,
                                          coeff_power=coeff_power, **args)
    kernel_out = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                                  view_params,
                                                  coeff_power=coeff_power,
                                                  **args)
    assert _rel_max(kernel_out, reference) <= tol


@requires_cuda
@pytest.mark.parametrize("num_pixels", [1, 3 * PARALLEL_BACK_BLOCK_P + 7])
def test_parallel_back_kernel_pixel_padding(num_pixels):
    # Poison the padding: a pixel count that is not a multiple of the kernel's
    # pixel tile pads the last block with lanes that must contribute exactly
    # nothing.  Two independent statements of that -- parity against the torch
    # body, and the invariant that a pixel's output does not depend on which
    # lane of which block it landed in (the same pixels inside a LARGER subset
    # must give the same values).
    model = _parallel_model()
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    subset = pixel_indices[:num_pixels]
    reference = _parallel_back_view_batch(sinogram, subset, view_params, **args)
    kernel_out = _parallel_back_view_batch_triton(sinogram, subset,
                                                  view_params, **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    assert _rel_max(kernel_out, reference) <= 1e-5

    full = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                            view_params, **args)
    assert _rel_max(kernel_out, full[:num_pixels]) <= 1e-6


@requires_cuda
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_parallel_forward_kernel_parity(variant):
    # As for the back kernel: the geometry reaches the forward kernel only
    # through the one eager builder it shares with the torch body, so all
    # three variants exercise the same kernel with different contract values.
    # The forward body takes no coeff_power.
    model = _parallel_model(**VARIANTS[variant])
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    reference = _parallel_forward_view_batch(values, pixel_indices,
                                             view_params, **args)
    kernel_out = _parallel_forward_view_batch_triton(values, pixel_indices,
                                                     view_params, **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    rel = _rel_max(kernel_out, reference)
    print(f"parallel forward triton parity ({variant}, "
          f"det_channel_radius={args['det_channel_radius']}): rel_max = {rel:.2e}")
    assert rel <= 1e-5


@requires_cuda
def test_parallel_kernel_pair_adjointness():
    # Two pairings, both <F x, a> == <x, B a>.  First the KERNEL forward
    # against the TORCH back body, the mirror of test_parallel_back_kernel_
    # adjointness, which holds the forward side fixed to the torch body
    # instead.  Then the pairing that actually ships once both kernels are on:
    # KERNEL forward against KERNEL back.  A convention that drifted in BOTH
    # kernels together would pass the two one-sided statements and fail the
    # kernel-pair one.
    model = _parallel_model()
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    forward = _parallel_forward_view_batch_triton(values, pixel_indices,
                                                  view_params, **args)
    torch_back = _parallel_back_view_batch(sinogram, pixel_indices,
                                           view_params, **args)
    lhs = float((forward * sinogram).sum())
    rhs = float((values * torch_back).sum())
    rel = abs(lhs - rhs) / max(abs(rhs), 1e-30)
    print(f"parallel forward triton adjointness: lhs {lhs:.6f}, "
          f"rhs {rhs:.6f}, rel {rel:.2e}")
    assert rel <= 1e-4

    back = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                            view_params, **args)
    rhs = float((values * back).sum())
    rel = abs(lhs - rhs) / max(abs(rhs), 1e-30)
    print(f"parallel kernel-pair adjointness: lhs {lhs:.6f}, rhs {rhs:.6f}, "
          f"rel {rel:.2e}")
    assert rel <= 1e-4


@requires_cuda
@pytest.mark.parametrize("sorted_forward", ["0", "1"])
@pytest.mark.parametrize("num_pixels", [1, 3 * PARALLEL_FWD_BLOCK_P + 7])
def test_parallel_forward_kernel_pixel_padding(num_pixels, sorted_forward, monkeypatch):
    # Poison the padding: a pixel count that is not a multiple of the kernel's
    # pixel tile pads the last block with lanes whose atomics must be masked
    # off entirely.  Two independent statements of that -- parity against the
    # torch body, and additivity over a pixel SPLIT (the forward sums all
    # pixels into one sinogram, so a subset's output is a partial sum, and the
    # two parts must reassemble the whole however the blocks were padded).
    monkeypatch.setenv("MBIRTORCH_SORTED_FORWARD", sorted_forward)
    model = _parallel_model()
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    subset, rest = pixel_indices[:num_pixels], pixel_indices[num_pixels:]
    reference = _parallel_forward_view_batch(values[:num_pixels], subset,
                                             view_params, **args)
    kernel_out = _parallel_forward_view_batch_triton(values[:num_pixels],
                                                     subset, view_params,
                                                     **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    assert _rel_max(kernel_out, reference) <= 1e-5

    full = _parallel_forward_view_batch_triton(values, pixel_indices,
                                               view_params, **args)
    rest_out = _parallel_forward_view_batch_triton(values[num_pixels:], rest,
                                                   view_params, **args)
    assert _rel_max(kernel_out + rest_out, full) <= 1e-5


@requires_cuda
def test_parallel_kernels_span_several_row_chunks():
    # Every shape above is narrower than the kernels' row tile, so the row grid
    # axis holds exactly one program and a bug in its offset would not show.
    # _tile_size caps the tile at next_pow2(extent), so forcing a second chunk
    # takes more rows than the pinned tile: this shape gives the back kernel
    # several row chunks and the forward kernel at least two.
    shape = (4, 4 * PARALLEL_BACK_BLOCK_R, 16)
    model = _parallel_model(shape=shape)
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    assert int(sinogram.shape[1]) > PARALLEL_BACK_BLOCK_R
    assert int(values.shape[1]) > PARALLEL_FWD_BLOCK_R

    back_ref = _parallel_back_view_batch(sinogram, pixel_indices, view_params,
                                         **args)
    back_out = _parallel_back_view_batch_triton(sinogram, pixel_indices,
                                                view_params, **args)
    back_rel = _rel_max(back_out, back_ref)
    fwd_ref = _parallel_forward_view_batch(values, pixel_indices, view_params,
                                           **args)
    fwd_out = _parallel_forward_view_batch_triton(values, pixel_indices,
                                                  view_params, **args)
    fwd_rel = _rel_max(fwd_out, fwd_ref)
    print(f"parallel triton multi-row-chunk ({sinogram.shape[1]} rows): "
          f"back rel_max = {back_rel:.2e}, forward rel_max = {fwd_rel:.2e}")
    assert back_rel <= 1e-5
    assert fwd_rel <= 1e-5


# ── a sinogram in the order of the kernels ───────────────────────
@requires_cuda
@pytest.mark.parametrize("row_start,num_rows", [(0, None), (3, 6), (20, 21), (40, 1)])
def test_parallel_back_kernel_selects_rows_of_a_stored_sinogram(row_start, num_rows):
    # The kernel starts at a multiple of 16 rows, so it also computes other slices.  The result
    # must not contain them.
    model = _parallel_model(shape=(3, 41, 7))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    kernel_order = _parallel_kernel_order(41, 7, det_row_radius=0)
    stored = kernel_order.stored_copy(sinogram)
    rows = slice(row_start, None if num_rows is None else row_start + num_rows)
    expected = _parallel_back_view_batch_triton(sinogram[:, rows], pixel_indices, view_params,
                                                **args)
    args.update(slice_start=row_start, band_slices=num_rows, kernel_order=kernel_order)
    out = _parallel_back_view_batch_triton(stored, pixel_indices, view_params, **args)
    assert torch.equal(out, expected)
    # A second call adds into the memory of the first result.
    again = _parallel_back_view_batch_triton(stored, pixel_indices, view_params,
                                             accumulate_into=out, **args)
    assert again.data_ptr() == out.data_ptr()
    assert torch.equal(again, 2 * expected)


@requires_cuda
def test_parallel_back_kernel_with_more_than_2_31_values_in_a_batch():
    # The first values of neighboring views are 2**30 values apart, so the offset of the third
    # view does not fit in a 32-bit integer.
    model = _parallel_model(shape=(3, 41, 7))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    kernel_order = _parallel_kernel_order(41, 7, det_row_radius=0)
    stored = kernel_order.stored_copy(sinogram)
    expected = _parallel_back_view_batch_triton(stored, pixel_indices, view_params,
                                                kernel_order=kernel_order, **args)
    num_values = 2 * 2 ** 30 + stored[0].numel()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(stored.device)[0] < 4 * num_values:
        pytest.skip("this test needs 8.6 GB of free GPU memory")
    distant_views = torch.empty(num_values, device=stored.device).as_strided(
        stored.shape, (2 ** 30, kernel_order.stored_rows, 1))
    distant_views.copy_(stored)
    out = _parallel_back_view_batch_triton(distant_views, pixel_indices, view_params,
                                           kernel_order=kernel_order, **args)
    assert torch.equal(out, expected)


@requires_cuda
@pytest.mark.parametrize("num_rows", [41, 100, LARGEST_PROGRAM_ROWS + 1])
@pytest.mark.parametrize("sorted_forward", ["0", "1"])
def test_parallel_forward_kernels_add_into_a_stored_sinogram(sorted_forward, num_rows, monkeypatch):
    # The sorted kernel reads 16 pixels at once for 41 rows, 8 pixels for 100 rows, and one pixel for
    # the largest number of rows.
    monkeypatch.setenv("MBIRTORCH_SORTED_FORWARD", sorted_forward)
    model = _parallel_model(shape=(3, num_rows, 7))
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    kernel_order = _parallel_kernel_order(num_rows, 7, det_row_radius=0)
    expected = _parallel_forward_view_batch_triton(values, pixel_indices, view_params, **args)
    stored = kernel_order.zeros(3, values.device)
    for _ in range(2):
        _parallel_forward_view_batch_triton(values, pixel_indices, view_params,
                                            accumulate_into=stored, kernel_order=kernel_order,
                                            **args)
    assert _rel_max(kernel_order.usual_view(stored), 2 * expected) <= 1e-5
    assert not any(rows.any() for rows in kernel_order.rows_of_zeros(stored))
    # With replace=True, the kernel writes every value, also in the rows outside the detector.
    stored.fill_(float("nan"))
    _parallel_forward_view_batch_triton(values, pixel_indices, view_params, replace=True,
                                        accumulate_into=stored, kernel_order=kernel_order, **args)
    assert _rel_max(kernel_order.usual_view(stored), expected) <= 1e-5
    assert not any(rows.any() for rows in kernel_order.rows_of_zeros(stored))


# ── the forward kernel that sorts the pixels by channel ─────────
# This kernel is the default, so every forward test above already uses it.  The tests below reach
# the cases that the small shapes do not reach.


@requires_cuda
def test_sorted_and_tap_forward_kernels_agree(monkeypatch):
    model = _parallel_model()
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    outputs = []
    for sorted_forward in ("0", "1"):
        monkeypatch.setenv("MBIRTORCH_SORTED_FORWARD", sorted_forward)
        outputs.append(_parallel_forward_view_batch_triton(values, pixel_indices, view_params,
                                                           **args))
    assert _rel_max(outputs[1], outputs[0]) <= 1e-5


@requires_cuda
@pytest.mark.parametrize("num_rows", [12, 100, LARGEST_PROGRAM_ROWS + 1])
@pytest.mark.parametrize("case", ["empty_channels", "wide_voxels", "pixels_outside_detector",
                                  "last_group_of_views"])
def test_sorted_forward_kernel_with_several_blocks_of_channels(case, num_rows):
    """In every case, the detector has more channels than one program computes, and the last program
    has fewer channels than the others.  The kernel reads 16 pixels at once for 12 rows, 8 pixels
    for 100 rows, and one pixel for the largest number of rows.

    empty_channels: The projection has so few pixels that no pixel projects to most of the channels.
    wide_voxels: Each voxel can project to five channels, so the programs share more pixels.
    pixels_outside_detector: The detector does not cover the volume.  Some pixels project to no
    channel, and others project only to the first or the last channel.
    last_group_of_views: The number of views is not a multiple of the group size.
    """
    channels, views = 3 * PARALLEL_SORTED_BLOCK_C + 5, 6
    if case == "last_group_of_views":
        views = PARALLEL_SORTED_VIEW_GROUP + 3
    model = _parallel_model(shape=(views, num_rows, channels),
                            row_aspect=3.0 if case == "wide_voxels" else 1.0)
    if case == "pixels_outside_detector":
        model.set_params(no_warning=True, det_channel_offset=0.4 * channels)
    _, pixel_indices, view_params, args = _body_inputs(model)
    assert args["det_channel_radius"] == (2 if case == "wide_voxels" else 1)
    if case == "empty_channels":
        pixel_indices = pixel_indices[::103].contiguous()
    values = _voxel_values(model, pixel_indices)
    reference = _parallel_forward_view_batch(values, pixel_indices, view_params, **args)
    kernel_out = _parallel_forward_view_batch_triton(values, pixel_indices, view_params, **args)
    assert kernel_out.shape == reference.shape
    assert _rel_max(kernel_out, reference) <= 1e-5
    # The kernel uses no atomic additions, so a second launch gives the same bits.
    again = _parallel_forward_view_batch_triton(values, pixel_indices, view_params, **args)
    assert torch.equal(again, kernel_out)
