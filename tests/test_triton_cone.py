"""Value gates for the Triton cone kernels (the back and forward bodies).

Each kernel is an alternative view-batch BODY, so every gate here compares it
against the torch body it replaces at the same inputs: parity across the
geometry variants (flat, curved, helical) at every coefficient power the body
takes, the explicit adjointness pairing against the OTHER direction's torch
body, and the poison-the-padding class (a pixel count that is not a multiple
of the kernel's pixel tile, where the padded lanes must contribute exactly
nothing).

One more class sits beside those.  Each wrapper rounds its width argument up
to a multiple of 16 before the launch -- the back's slice band, the forward's
detector row count -- so a width that is not one is computed with extra
columns that the wrapper then slices off.  Those tests read the values and
the returned view's stride, which is the width the wrapper really allocated.

Tolerances follow the design's
value gate -- rel 1e-5 on the gradient path, 1e-4 at coeff_power 2 -- which is
the mbirjax rounding carve-out for the kernels' sqrt-vs-atan2 cone divisor.

The forward kernel scatters with float atomics, so its sums are reordered from
launch to launch and it is not bit-reproducible; 1e-5 covers that too.

Every test here launches a kernel, so it needs CUDA and skips without it.  The
exceptions are the four tests that use _use_fake_gpu.
"""

import types

import numpy as np
import pytest
import torch

import mbirtorch
from mbirtorch import kernel_availability, triton_cone
from mbirtorch._utils import padded_kernel_width
from mbirtorch.cone_beam import _cone_back_view_batch, _cone_forward_view_batch
from mbirtorch.triton_cone import (BACK_BLOCK_SLICES, BACK_MAX_LOADS,
                                   BACK_SMALL_LAUNCH_MAX_GROUPS, BACK_SMALL_LAUNCH_VOXELS,
                                   CONE_BACK_MAX_GROUPS, CONE_BACK_NUM_WARPS, CONE_FWD_BLOCK_P,
                                   CONE_FWD_BLOCK_R, CONE_FWD_MIN_TILE, CONE_FWD_NUM_WARPS,
                                   HIP_THREAD_LIMIT,
                                   _back_slice_ranges, _cone_back_view_batch_triton,
                                   _cone_forward_view_batch_triton, _forward_grid,
                                   _forward_num_warps, _tile_size)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the hand-written Triton kernels need a CUDA device")


def _cone_model(curved=False, helical=False, shape=(6, 12, 12), device="cuda",
                compile_mode="off"):
    angles = np.linspace(0, 2 * np.pi, shape[0], endpoint=False)
    z_shifts = (np.linspace(-1.5, 1.5, shape[0]).astype(np.float32)
                if helical else None)
    model = mbirtorch.ConeBeamModel(shape, angles,
                                    source_detector_dist=4 * shape[2],
                                    source_iso_dist=2 * shape[2],
                                    helical_z_shifts=z_shifts,
                                    use_curved_detector=curved, 
                                    compile_mode=compile_mode)
    model.configure_devices(devices=[device])
    model.set_params(no_warning=True, verbose=0)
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
    view_params = torch.as_tensor(model.get_params('view_params_array'),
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
    return float((out - ref).abs().max() / max(float(ref.abs().max()), 1e-30))


@requires_cuda
@pytest.mark.parametrize("geometry,coeff_power,tol", [("flat", 1, 1e-5), ("curved", 1, 1e-5),
                                                     ("helical", 1, 1e-5), ("flat", 2, 1e-4)])
def test_cone_back_kernel_parity(geometry, coeff_power, tol):
    # Curved detectors and helical z shifts reach the kernel only through the
    # two eager builders it shares with the torch body, so all three variants
    # exercise the same kernel with different contract values.
    model = _cone_model(curved=(geometry == "curved"),
                        helical=(geometry == "helical"))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _cone_back_view_batch(sinogram, pixel_indices, view_params,
                                      coeff_power=coeff_power, **args)
    kernel_out = _cone_back_view_batch_triton(sinogram, pixel_indices,
                                              view_params,
                                              coeff_power=coeff_power, **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    rel = _rel_max(kernel_out, reference)
    print(f"cone back triton parity ({geometry}, coeff_power={coeff_power}): "
          f"rel_max = {rel:.2e}")
    assert rel <= tol


@requires_cuda
@pytest.mark.parametrize("direction,case", [("back", 5), ("back", 16),
                                            ("forward", ((6, 12, 12), 12)),
                                            ("forward", ((6, 32, 20), 32)),
                                            ("forward", ((6, 136, 20), 136))])
def test_cone_kernel_pads_the_width_argument_to_a_multiple_of_16(direction,
                                                                 case):
    """Each wrapper launches its width argument rounded up to a multiple of 16.

    The back kernel's width argument is its SLICE BAND and the forward
    kernel's is its DETECTOR ROW count; in both directions that width is the
    launch's vector axis and the returned view's row stride.  The values must
    be the torch body's at the design's 1e-5 gate whether or not the width was
    rounded up, and the returned view's stride must be the width the wrapper
    really allocated -- the real width when it is already a multiple of 16,
    the path that has to stay exactly what it was.

    Back: a 32-slice volume makes both cases reachable, since bands of 16 and
    32 need no padding and bands of 5 and 12 do.  Each banded call is also
    compared against the unbanded call over the same slices, so the columns
    the rounding added changed nothing.  The last band of the 5-slice tiling
    is 2 slices long, so its padded columns address slices past the end of the
    volume, which is the case the kernel's address clamps exist for.

    Forward: the 12-row detector is rounded up to 16 and the 32-row one is
    not, so both paths are exercised.  The 136-row detector is rounded up to 144,
    and each program of the kernel computes these rows in two blocks.
    """
    if direction == "back":
        band_slices = case
        model = _cone_model(shape=(6, 32, 20))
        sinogram, pixel_indices, view_params, args = _body_inputs(model)
        num_slices = int(args['num_slices'])
        assert num_slices == 32
        unbanded = _cone_back_view_batch_triton(sinogram, pixel_indices,
                                                view_params, **args)
        for slice_start in range(0, num_slices, band_slices):
            length = min(band_slices, num_slices - slice_start)
            banded = _cone_back_view_batch_triton(
                sinogram, pixel_indices, view_params, slice_start=slice_start,
                band_slices=length, **args)
            reference = _cone_back_view_batch(
                sinogram, pixel_indices, view_params, slice_start=slice_start,
                band_slices=length, **args)
            assert banded.shape == reference.shape
            assert bool(banded.isfinite().all())
            assert _rel_max(banded, reference) <= 1e-5
            window = unbanded[:, slice_start:slice_start + length]
            assert _rel_max(banded, window) <= 1e-6
            padded = padded_kernel_width(length)
            assert banded.stride(0) == padded, (length, padded)
            assert banded.is_contiguous() == (padded == length)
        return

    shape, detector_rows = case
    model = _cone_model(shape=shape)
    _, pixel_indices, view_params, args = _body_inputs(model)
    assert int(args['num_rows_r']) == detector_rows
    values = _voxel_values(model, pixel_indices)
    kernel_out = _cone_forward_view_batch_triton(values, pixel_indices,
                                                 view_params, **args)
    reference = _cone_forward_view_batch(values, pixel_indices, view_params,
                                         **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    assert _rel_max(kernel_out, reference) <= 1e-5
    # The transpose puts the channel-major row stride last.
    assert kernel_out.stride(2) == padded_kernel_width(detector_rows)


@requires_cuda
def test_cone_back_kernel_adjointness():
    # <F x, a> == <x, B a> with F the TORCH forward body and B the kernel: the
    # pairing the whole projector contract rests on, and the check that would
    # catch a weight or index convention that drifted only in the kernel.
    model = _cone_model()
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    num_slices = int(args['num_slices'])
    generator = torch.Generator().manual_seed(3)
    values = torch.rand((pixel_indices.shape[0], num_slices),
                        generator=generator).to(model.torch_device)
    forward = _cone_forward_view_batch(values, pixel_indices, view_params,
                                       **args)
    back = _cone_back_view_batch_triton(sinogram, pixel_indices, view_params,
                                        **args)
    lhs = float((forward * sinogram).sum())
    rhs = float((values * back).sum())
    rel = abs(lhs - rhs) / max(abs(rhs), 1e-30)
    print(f"cone back triton adjointness: lhs {lhs:.6f}, rhs {rhs:.6f}, "
          f"rel {rel:.2e}")
    assert rel <= 1e-4


@requires_cuda
@pytest.mark.parametrize("num_pixels", [1, 31])
def test_cone_back_kernel_pixel_padding(num_pixels):
    # Poison the padding: a pixel count that is not a multiple of the kernel's
    # pixel tile pads the last block with lanes that must contribute exactly
    # nothing.  Two independent statements of that -- parity against the torch
    # body, and the invariant that a pixel's output does not depend on which
    # lane of which block it landed in (the same pixels inside a LARGER subset
    # must give the same values).
    model = _cone_model()
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    subset = pixel_indices[:num_pixels]
    reference = _cone_back_view_batch(sinogram, subset, view_params, **args)
    kernel_out = _cone_back_view_batch_triton(sinogram, subset, view_params,
                                              **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    assert _rel_max(kernel_out, reference) <= 1e-5

    full = _cone_back_view_batch_triton(sinogram, pixel_indices, view_params,
                                        **args)
    assert _rel_max(kernel_out, full[:num_pixels]) <= 1e-6


@requires_cuda
@pytest.mark.parametrize("small_launch_voxels", [0, BACK_SMALL_LAUNCH_VOXELS])
@pytest.mark.parametrize("num_slices", [10, 40, 70, 150, 300, 600, 1000])
def test_cone_back_kernel_number_of_slices(num_slices, small_launch_voxels, monkeypatch):
    # The sizes of the programs and the number of launches depend on the number of slices.  If
    # small_launch_voxels is 0, this small problem runs the programs of a large launch.
    monkeypatch.setattr(triton_cone, 'BACK_SMALL_LAUNCH_VOXELS', small_launch_voxels)
    model = _cone_model(shape=(3, num_slices, 12))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _cone_back_view_batch(sinogram, pixel_indices, view_params, **args)
    kernel_out = _cone_back_view_batch_triton(sinogram, pixel_indices, view_params, **args)
    # The weight of a tap is computed from a row coordinate, which is as large as the number of
    # rows.  The kernel and the torch function round this float32 number in different ways.  With
    # 600 rows, the weights then differ by up to about 4e-5.
    assert _rel_max(kernel_out, reference) <= 1e-4
    # A second call adds the same values to the output, in every launch.
    expected = 2 * kernel_out
    _cone_back_view_batch_triton(sinogram, pixel_indices, view_params,
                                 accumulate_into=kernel_out, **args)
    assert torch.equal(kernel_out, expected)


def _use_fake_gpu(monkeypatch, **properties):
    """This function makes the kernel module see a GPU with these properties.  A test of the sizes
    of a launch then needs no GPU."""
    target = types.SimpleNamespace(**properties)
    driver = types.SimpleNamespace(active=types.SimpleNamespace(get_current_target=lambda: target))
    monkeypatch.setattr(triton_cone, 'triton',
                        types.SimpleNamespace(runtime=types.SimpleNamespace(driver=driver)))


@pytest.mark.parametrize("threads_per_warp", [32, 64])
@pytest.mark.parametrize("max_groups", [8, 16])
@pytest.mark.parametrize("radii", [(1, 1), (1, 2), (2, 2), (5, 5)])
@pytest.mark.parametrize("num_pixels", [1, 10 ** 6])
def test_back_slice_ranges(threads_per_warp, max_groups, radii, num_pixels, monkeypatch):
    # The back kernels compute every slice in exactly one launch.
    _use_fake_gpu(monkeypatch, warp_size=threads_per_warp)
    num_taps = (2 * radii[0] + 1) * (2 * radii[1] + 1)
    for num_slices in range(16, 2049, 16):
        ranges = _back_slice_ranges(num_slices, num_pixels, *radii, 4, max_groups)
        end = 0
        for first_slice, num_programs, sizes in ranges:
            assert first_slice == end
            program_slices = sizes['GROUPS'] * sizes['GROUP_SLICES']
            end += num_programs * program_slices
            # Every thread of the 4 warps has its own pixel or slice.
            assert sizes['BLOCK_P'] * sizes['GROUP_SLICES'] == 4 * threads_per_warp
            assert sizes['GROUPS'] == 1 or sizes['GROUPS'] * num_taps <= max(BACK_MAX_LOADS,
                                                                             9 * max_groups)
        if num_pixels == 1:
            assert len(ranges) == 1 and sizes['GROUPS'] <= BACK_SMALL_LAUNCH_MAX_GROUPS
            assert num_slices <= end < num_slices + program_slices
        else:
            assert num_slices <= end <= num_slices + program_slices / 4


@pytest.mark.parametrize("threads_per_warp", [32, 64])
def test_kernel_check_runs_the_largest_programs(threads_per_warp, monkeypatch):
    # The check of the back kernel at its first use must cover the programs of a large scan.
    _, pixel_indices, _, args = kernel_availability._cone_self_check_problem('cpu')
    _use_fake_gpu(monkeypatch, warp_size=threads_per_warp)
    ranges = _back_slice_ranges(padded_kernel_width(args['num_slices']), len(pixel_indices),
                                args['det_channel_radius'], args['det_row_radius'],
                                CONE_BACK_NUM_WARPS, CONE_BACK_MAX_GROUPS)
    _, _, sizes = ranges[0]
    assert sizes['GROUPS'] * sizes['GROUP_SLICES'] == BACK_BLOCK_SLICES


@pytest.mark.parametrize("threads_per_warp", [32, 64])
def test_forward_num_warps(threads_per_warp, monkeypatch):
    # With the assembly instruction, a program must not have more threads than values.
    _use_fake_gpu(monkeypatch, warp_size=threads_per_warp)
    for num_rows in (16, 32, 64, 128, 1024):
        block_r = _tile_size(CONE_FWD_BLOCK_R, num_rows, CONE_FWD_MIN_TILE)
        num_warps = _forward_num_warps(CONE_FWD_NUM_WARPS, CONE_FWD_BLOCK_P * block_r)
        assert 1 <= num_warps <= CONE_FWD_NUM_WARPS
        assert num_warps * threads_per_warp <= CONE_FWD_BLOCK_P * block_r


@pytest.mark.parametrize("backend,num_pixels,expected_group", [("hip", 2 ** 24 - 8, 4),
                                                               ("hip", 2 ** 24, 1),
                                                               ("cuda", 2 ** 24, 4)])
def test_forward_grid(backend, num_pixels, expected_group, monkeypatch):
    # In this test, a program has 512 threads for 8 pixels.  With groups of 4 views, 2 ** 24 pixels
    # need as many threads as HIP does not support.
    _use_fake_gpu(monkeypatch, backend=backend, warp_size=64)
    grid, view_group = _forward_grid(num_pixels, num_views=6, block_p=8, view_group=4, num_warps=8)
    assert view_group == expected_group
    assert grid == (num_pixels // 8 * view_group, {4: 2, 1: 6}[view_group])
    assert backend == "cuda" or grid[0] * 512 < HIP_THREAD_LIMIT


@requires_cuda
@pytest.mark.parametrize("coeff_power,tol", [(1, 1e-5), (2, 1e-4)])
def test_cone_back_kernel_outside_detector_rows(coeff_power, tol):
    # The volume extends past the detector rows at both ends.  The kernel reads the zeros in
    # its sinogram copy there, so the first and the last slice must be exactly zero.
    model = _cone_model()
    num_rows, num_cols, num_slices = model.get_params('recon_shape')
    model.set_params(no_warning=True,
                     recon_shape=(num_rows, num_cols, 4 * num_slices))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _cone_back_view_batch(sinogram, pixel_indices, view_params,
                                      coeff_power=coeff_power, **args)
    kernel_out = _cone_back_view_batch_triton(sinogram, pixel_indices,
                                              view_params,
                                              coeff_power=coeff_power, **args)
    assert not bool(reference[:, [0, -1]].any())
    assert not bool(kernel_out[:, [0, -1]].any())
    assert _rel_max(kernel_out, reference) <= tol


@requires_cuda
@pytest.mark.parametrize("coeff_power,tol", [(1, 1e-5), (2, 1e-4)])
def test_cone_back_kernel_outside_detector_channels(coeff_power, tol):
    # The volume is twice as wide as the detector.  Many pixels therefore project to channels
    # that do not exist, on both sides of the detector.
    model = _cone_model()
    num_rows, num_cols, num_slices = model.get_params('recon_shape')
    model.set_params(no_warning=True,
                     recon_shape=(2 * num_rows, 2 * num_cols, num_slices))
    sinogram, pixel_indices, view_params, args = _body_inputs(model)
    reference = _cone_back_view_batch(sinogram, pixel_indices, view_params,
                                      coeff_power=coeff_power, **args)
    kernel_out = _cone_back_view_batch_triton(sinogram, pixel_indices,
                                              view_params,
                                              coeff_power=coeff_power, **args)
    assert _rel_max(kernel_out, reference) <= tol


@requires_cuda
@pytest.mark.parametrize("geometry", ["flat", "curved", "helical"])
def test_cone_forward_kernel_parity(geometry):
    # As for the back kernel: curved detectors and helical z shifts reach the
    # forward kernel only through the two eager builders it shares with the
    # torch body, so all three variants exercise the same kernel with
    # different contract values.  The forward body takes no coeff_power.
    model = _cone_model(curved=(geometry == "curved"),
                        helical=(geometry == "helical"))
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    reference = _cone_forward_view_batch(values, pixel_indices, view_params,
                                         **args)
    kernel_out = _cone_forward_view_batch_triton(values, pixel_indices,
                                                 view_params, **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    rel = _rel_max(kernel_out, reference)
    print(f"cone forward triton parity ({geometry}): rel_max = {rel:.2e}")
    assert rel <= 1e-5


@requires_cuda
@pytest.mark.parametrize("num_rows", [12, 30, 60, 150])
def test_cone_forward_kernel_number_of_rows(num_rows):
    # The four cases use the four sizes of a program.  The volume is twice as wide as the detector.
    # The kernel must not add the pixels that project to channels that do not exist.
    model = _cone_model(shape=(6, num_rows, 12))
    recon_rows, recon_cols, num_slices = model.get_params('recon_shape')
    model.set_params(no_warning=True,
                     recon_shape=(2 * recon_rows, 2 * recon_cols, num_slices))
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    reference = _cone_forward_view_batch(values, pixel_indices, view_params, **args)
    kernel_out = _cone_forward_view_batch_triton(values, pixel_indices, view_params, **args)
    assert _rel_max(kernel_out, reference) <= 1e-5


@requires_cuda
def test_cone_kernels_with_pixels_behind_the_source():
    # The source is 2.75 from the axis, and the corner pixels are 2.83 from it.  In the views at 45
    # degrees, one corner is therefore behind the source.  Its weights in the channel direction are
    # negative, and the kernels must use them as the torch functions do.
    model = _cone_model(shape=(8, 6, 7))
    model.set_params(no_warning=True, source_iso_dist=2.75, source_detector_dist=3.0,
                     delta_voxel=1.0, recon_shape=(5, 5, 5))
    sinogram, _, view_params, args = _body_inputs(model)
    pixel_indices = torch.arange(25, device=sinogram.device)
    values = _voxel_values(model, pixel_indices)
    for torch_function, kernel_function, inputs in (
            (_cone_back_view_batch, _cone_back_view_batch_triton, sinogram),
            (_cone_forward_view_batch, _cone_forward_view_batch_triton, values)):
        reference = torch_function(inputs, pixel_indices, view_params, **args)
        kernel_out = kernel_function(inputs, pixel_indices, view_params, **args)
        assert _rel_max(kernel_out, reference) <= 1e-5


@requires_cuda
@pytest.mark.parametrize("num_pixels", [1, 3 * CONE_FWD_BLOCK_P + 7])
def test_cone_forward_kernel_pixel_padding(num_pixels):
    # Poison the padding: a pixel count that is not a multiple of the kernel's
    # pixel tile pads the last block with lanes whose atomics must be masked
    # off entirely.  Two independent statements of that -- parity against the
    # torch body, and additivity over a pixel SPLIT (the forward sums all
    # pixels into one sinogram, so a subset's output is a partial sum, and the
    # two parts must reassemble the whole however the blocks were padded).
    model = _cone_model()
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices)
    subset, rest = pixel_indices[:num_pixels], pixel_indices[num_pixels:]
    reference = _cone_forward_view_batch(values[:num_pixels], subset,
                                         view_params, **args)
    kernel_out = _cone_forward_view_batch_triton(values[:num_pixels], subset,
                                                 view_params, **args)
    assert kernel_out.shape == reference.shape
    assert bool(kernel_out.isfinite().all())
    assert _rel_max(kernel_out, reference) <= 1e-5

    full = _cone_forward_view_batch_triton(values, pixel_indices, view_params,
                                           **args)
    rest_out = _cone_forward_view_batch_triton(values[num_pixels:], rest,
                                               view_params, **args)
    assert _rel_max(kernel_out + rest_out, full) <= 1e-5


@requires_cuda
@pytest.mark.parametrize("slice_start,num_slices", [(5, 1), (4, 3)])
def test_cone_forward_kernel_slice_range(slice_start, num_slices):
    # The detector rows extend past the slice range at both ends.  The kernel reads no voxel
    # outside the range, so the first and the last row must be exactly zero.
    model = _cone_model()
    _, pixel_indices, view_params, args = _body_inputs(model)
    values = _voxel_values(model, pixel_indices, num_cols=num_slices)
    reference = _cone_forward_view_batch(values, pixel_indices, view_params,
                                         slice_start=slice_start, **args)
    kernel_out = _cone_forward_view_batch_triton(values, pixel_indices,
                                                 view_params,
                                                 slice_start=slice_start, **args)
    assert not bool(reference[:, [0, -1]].any())
    assert not bool(kernel_out[:, [0, -1]].any())
    assert _rel_max(kernel_out, reference) <= 1e-5


@requires_cuda
@pytest.mark.parametrize("geometry", ["cone", "parallel"])
def test_back_kernel_adds_into_its_output_bit_for_bit(geometry, monkeypatch):
    # The back kernel adds each view batch into the running sum.  The result must equal the
    # loop that adds a new output array for each batch with add_.  Both widths are padded.
    if geometry == "cone":
        model = _cone_model(shape=(24, 12, 20))
    else:
        model = mbirtorch.ParallelBeamModel(
            (24, 12, 20), np.linspace(0, np.pi, 24, endpoint=False), compile_mode="off")
        model.configure_devices(devices=["cuda"])
        model.set_params(no_warning=True, verbose=0)
    model.view_batch_size = 5
    back_body = model._view_batch_bodies()[1]
    assert back_body._adds_into_output
    generator = torch.Generator().manual_seed(0)
    sinogram = torch.rand(tuple(model.get_params('sinogram_shape')),
                          generator=generator).to("cuda")
    added_in_kernel = model.back_project(sinogram)
    monkeypatch.setattr(back_body, '_adds_into_output', False)
    added_with_add_ = model.back_project(sinogram)
    assert torch.equal(torch.as_tensor(added_in_kernel), torch.as_tensor(added_with_add_))
