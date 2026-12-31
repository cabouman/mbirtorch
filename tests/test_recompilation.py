"""These tests check that a new parameter value does not make torch compile a function again.
A compilation takes several seconds, so a value that changes with the data must not cause one."""

import numpy as np
import pytest
import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

import mbirtorch
from mbirtorch import projectors


@pytest.fixture(autouse=True)
def no_compiled_versions():
    """This fixture removes the compiled versions of earlier tests, because they can hide a
    compilation.  It also removes the compiled functions of mbirtorch and their errors.  After a
    compile error in an earlier test, mbirtorch runs the function without compiling it."""
    torch.compiler.reset()
    projectors._COMPILE_CACHE.clear()
    projectors._COMPILE_ERRORS.clear()


def count_compiled_versions():
    """This function returns the number of versions that torch holds of each compiled function."""
    functions = {key[0] if isinstance(key, tuple) else key for key in projectors._COMPILE_CACHE}
    return {fn.__name__: len(_debug_get_cache_entry_list(fn.__code__)) for fn in functions}


def reconstruct(method, scale):
    """This function runs a small reconstruction or denoising problem.  Each value of ``scale``
    gives different data, regularization parameters, detector offset, and pixel partitions."""
    np.random.seed(round(100 * scale))
    if method.startswith('denoise'):
        shape = (16, 16, 4)
        noise = np.random.default_rng(0).standard_normal(shape)
        image = (np.ones(shape) + 0.1 * scale * noise).astype(np.float32)
        denoiser = mbirtorch.QGGMRFDenoiser(shape)
        denoiser.configure_devices(devices=['cpu'])
        if method == 'denoise':
            denoiser.denoise(image, max_iterations=2, print_logs=False, logfile_path=None)
        else:
            denoiser.denoise_stack(np.stack([image, image]), max_iterations=2)
        return denoiser.get_params('sigma_x')

    sinogram_shape = (12, 4, 16)
    sinogram = np.zeros(sinogram_shape, dtype=np.float32)
    sinogram[:, 1:-1, 4:-4] = scale
    model = mbirtorch.ParallelBeamModel(sinogram_shape, np.linspace(0, np.pi, 12, endpoint=False))
    model.configure_devices(devices=['cpu'])
    model.set_params(no_warning=True, det_channel_offset=0.1 * scale)
    options = dict(max_iterations=2, stop_threshold_change_pct=0.0, print_logs=False,
                   logfile_path=None)
    if method == 'recon':
        model.recon(sinogram, **options)
        return model.get_params('sigma_x')
    prox_input = np.zeros(model.get_params('recon_shape'), dtype=np.float32)
    model.prox_map(prox_input, sinogram, sigma_prox=0.01 * scale, **options)
    return model.get_params('sigma_prox')


@pytest.mark.parametrize('method', ['recon', 'prox_map', 'denoise', 'denoise_stack'])
def test_new_data_do_not_compile_again(method):
    first_sigma = reconstruct(method, 1.0)
    before = count_compiled_versions()
    # Torch treats the second value of a Python float differently from later values, so the test
    # uses three values.
    for scale in (1.1, 1.2):
        assert reconstruct(method, scale) != first_sigma
    assert sum(before.values()) > 0
    assert count_compiled_versions() == before
    assert not projectors._COMPILE_ERRORS


def test_new_geometry_values_do_not_compile_again():
    sinogram_shape = (8, 6, 16)
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    recon_shape = (16, 16, 6)

    def project(step):
        # A user may give a distance as an int.
        model = mbirtorch.ConeBeamModel(sinogram_shape, angles, source_detector_dist=100 + step,
                                        source_iso_dist=50 + step)
        scale = 1.0 + 0.001 * step
        model.configure_devices(devices=['cpu'])
        model.set_params(no_warning=True, recon_shape=recon_shape, delta_voxel=0.5 * scale,
                         delta_det_channel=scale, delta_det_row=scale, det_channel_offset=scale,
                         det_row_offset=scale, recon_slice_offset=scale)
        model.back_project(model.forward_project(np.ones(recon_shape, dtype=np.float32)))
        return model._get_psf_radii()

    radii = project(0)
    before = count_compiled_versions()
    for step in (1, 2):
        # Torch must compile again if the number of terms in a loop changes.
        assert project(step) == radii
    assert before['_cone_forward_view_batch'] > 0
    assert count_compiled_versions() == before
