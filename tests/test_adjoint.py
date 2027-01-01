"""Adjointness gate: <Ax, y> == <x, A'y> for each geometry on every device."""

import numpy as np
import pytest
import torch

import mbirtorch
from mbirtorch.parallel_beam import _parallel_back_view_batch, _parallel_back_view_batch_cpu

GEOMETRIES = ['parallel', 'cone', 'multiaxis', 'translation']


def small_model(geometry, device):
    """Return a small model of the given geometry on one device."""
    if geometry == 'parallel':
        shape = (40, 32, 32)
        angles = np.linspace(0, np.pi, shape[0], endpoint=False)
        model = mbirtorch.ParallelBeamModel(shape, angles)
    elif geometry == 'cone':
        shape = (24, 16, 16)
        angles = np.linspace(0, 2 * np.pi, shape[0], endpoint=False)
        model = mbirtorch.ConeBeamModel(shape, angles, source_detector_dist=4 * shape[2],
                                        source_iso_dist=2 * shape[2])
    elif geometry == 'multiaxis':
        n_views = 16
        az = np.linspace(0, np.pi, n_views, endpoint=False)
        el = np.linspace(-0.5, 0.5, n_views)
        model = mbirtorch.MultiAxisParallelModel((n_views, 24, 20), np.stack([az, el], axis=1))
    else:
        tvecs = mbirtorch.gen_translation_vectors(4, 4, x_spacing=3.0, z_spacing=2.0)
        model = mbirtorch.TranslationModel((tvecs.shape[0], 40, 32), tvecs,
                                           source_detector_dist=128.0, source_iso_dist=32.0)
    model.configure_devices(devices=[device])
    model.set_params(no_warning=True, verbose=0)
    return model


# The largest relative difference between <Ax, y> and <x, A'y>.
# Two runs on a GPU differ by about 1e-6, because the order of the sums is not fixed.
ADJOINT_TOLERANCE = 1e-4


def adjoint_error(model):
    """Return the relative difference between <Ax, y> and <x, A'y> for random x and y."""
    torch.manual_seed(0)
    recon_shape = model.get_params('recon_shape')
    pixels = torch.as_tensor(mbirtorch.gen_full_indices(
        recon_shape, use_ror_mask=model.get_params('use_ror_mask')), dtype=torch.int64,
        device=model.torch_device)
    x = torch.rand((pixels.shape[0], recon_shape[2]), device=model.torch_device)
    y = torch.rand(tuple(model.get_params('sinogram_shape')), device=model.torch_device)
    lhs = float(torch.sum(model.sparse_forward_project(x, pixels) * y))
    rhs = float(torch.sum(x * model.sparse_back_project(y, pixels)))
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)


@pytest.mark.parametrize('geometry', GEOMETRIES)
def test_projector_adjointness(geometry, any_device):
    assert adjoint_error(small_model(geometry, any_device)) < ADJOINT_TOLERANCE


# These values differ from the defaults of small_model.
CHANGED_PARAMS = {
    'parallel': dict(det_channel_offset=2.7, delta_det_channel=0.8, delta_voxel=1.3,
                     voxel_row_aspect=1.4),
    'cone': dict(det_channel_offset=1.7, det_row_offset=-1.3, delta_det_channel=0.8,
                 delta_det_row=1.5, delta_voxel=0.6, voxel_row_aspect=1.4,
                 voxel_slice_aspect=1.8, recon_slice_offset=0.7, use_curved_detector=True),
    'multiaxis': dict(det_channel_offset=1.7, det_row_offset=-1.3, delta_det_channel=0.8,
                      delta_det_row=1.5, delta_voxel=1.2, voxel_row_aspect=1.4,
                      voxel_slice_aspect=1.8, recon_slice_offset=2.3),
    'translation': dict(det_channel_offset=1.7, det_row_offset=-1.3, delta_det_channel=0.8,
                        delta_det_row=1.5, delta_voxel=0.3, voxel_row_aspect=40.0,
                        voxel_slice_aspect=1.8)}


@pytest.mark.parametrize('geometry', GEOMETRIES)
def test_projector_adjointness_with_changed_parameters(geometry, any_device):
    """The projectors stay adjoint for offsets, other pitches, and other voxel shapes.  The cone
    beam scan is also helical, and its detector is curved."""
    model = small_model(geometry, any_device)
    model.set_params(no_warning=True, **CHANGED_PARAMS[geometry])
    if geometry == 'cone':
        view_params = np.array(model.get_params('view_params_array'))
        view_params[:, 1] = np.linspace(-3.0, 3.0, len(view_params))
        model.set_params(no_warning=True, view_params_array=view_params)
    assert adjoint_error(model) < ADJOINT_TOLERANCE


# The ratios of the detector row pitch to the detector channel pitch in the test below.
ROW_TO_CHANNEL_PITCH_RATIOS = [0.4, 3.0, 5.0]


@pytest.mark.parametrize('pitch_ratio', ROW_TO_CHANNEL_PITCH_RATIOS)
def test_cone_adjointness_with_unequal_detector_pitches(pitch_ratio, any_device):
    """The cone beam projectors are adjoint when the detector pixels are not square."""
    model = small_model('cone', any_device)
    model.set_params(no_warning=True,
                     delta_det_row=pitch_ratio * model.get_params('delta_det_channel'))
    assert adjoint_error(model) < ADJOINT_TOLERANCE


# The two functions add the same terms in another order, so they differ only by rounding.
ROUNDING_TOLERANCE = 1e-5


@pytest.mark.parametrize('coeff_power', [1, 2])
def test_parallel_back_projection_of_the_cpu_matches_the_other_devices(coeff_power):
    """The parallel beam model uses its own back projection function on the CPU.  This function
    gives the same result as the function for the other devices."""
    torch.manual_seed(0)
    model = small_model('parallel', 'cpu')
    # With this offset, some pixels project outside the detector.
    model.set_params(det_channel_offset=5.3, delta_det_channel=0.8, no_warning=True)
    assert model._view_batch_bodies()[1] is _parallel_back_view_batch_cpu
    pixels = torch.as_tensor(mbirtorch.gen_full_indices(
        model.get_params('recon_shape'), use_ror_mask=False), dtype=torch.int64)
    angles = torch.as_tensor(model.get_params('angles'), dtype=torch.float32)
    # Both functions ignore the channels after the last channel of the model.
    num_views, num_rows, num_channels = model.get_params('sinogram_shape')
    sinogram = torch.rand(num_views, num_rows, num_channels + 1)
    result, expected = [
        function(sinogram, pixels, angles, coeff_power=coeff_power, **model._view_batch_args())
        for function in (_parallel_back_view_batch_cpu, _parallel_back_view_batch)]
    assert result.shape == expected.shape
    assert (result - expected).abs().max() < ROUNDING_TOLERANCE * expected.abs().max()


def test_parallel_back_projection_accepts_no_pixels(device):
    """A back projection of no pixels returns an array with no rows."""
    model = small_model('parallel', device)
    sinogram_shape = tuple(model.get_params('sinogram_shape'))
    result = model.sparse_back_project(torch.rand(sinogram_shape),
                                       torch.zeros(0, dtype=torch.int64))
    assert tuple(result.shape) == (0, sinogram_shape[1])
