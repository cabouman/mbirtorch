"""Crash guard for mbirtorch.estimate_resources: it reports every step and leaves the model unchanged."""
import numpy as np
import pytest

import mbirtorch
from mbirtorch import _memory_estimate, projectors


@pytest.fixture(autouse=True)
def _no_recorded_compile_errors(monkeypatch):
    """This function clears the compile errors that earlier tests recorded.  Those errors change the memory count."""
    monkeypatch.setattr(projectors, '_COMPILE_ERRORS', {})


def _small_model():
    """Return a small cone model on the CPU."""
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    model = mbirtorch.ConeBeamModel((24, 40, 32), angles, source_detector_dist=128.0,
                                    source_iso_dist=64.0, compile_mode='off')
    model.configure_devices(devices=['cpu'])
    model.set_params(no_warning=True, verbose=0)
    return model


def test_estimate_reports_and_leaves_the_model_unchanged():
    model = _small_model()
    before = model.get_params('recon_shape')
    estimate = mbirtorch.estimate_resources(model, gpu_model='H100', num_gpus=2)
    assert model.get_params('recon_shape') == before
    for step in (estimate.direct, estimate.recon, estimate.split):
        assert step.gpu_memory_gib > 0
        assert step.fits is True
    assert 'full reconstruction' in str(estimate)
    for step in (estimate.forward, estimate.back):
        assert step.gpu_memory_gib > 0
        assert step.time_minutes > 0
    assert 'forward projection' in str(estimate) and 'back projection' in str(estimate)
    assert mbirtorch.estimate_resources(model, gpu_memory_gb=2.0001).recon.fits is False


def test_single_device_forward_estimate_counts_every_pixel():
    """On one device the forward projection passes every pixel to one call, so the pixel
    batch that moves cylinders between devices must not shrink the estimate."""
    import torch
    one = [torch.device('cpu')]
    model = _small_model()
    full = max(model._estimate_memory(devices=one, workload='forward',
                                      weights=None).per_device_peaks())
    model.forward_project_pixel_batch = 16
    batched = max(model._estimate_memory(devices=one, workload='forward',
                                         weights=None).per_device_peaks())
    assert batched == full


@pytest.mark.parametrize('shape, measured_mib', [((512, 448, 384), 1184), ((513, 449, 385), 1400)])
def test_parallel_forward_estimate_covers_the_measured_peak(shape, measured_mib):
    """The peaks were measured on one H100.  The second case also needs a padded copy of the voxel
    values, because its number of slices is not a multiple of 16."""
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    model = mbirtorch.ParallelBeamModel(shape, angles)
    estimate = mbirtorch.estimate_resources(model, num_gpus=1).forward.gpu_memory_gib * 1024
    ratio = estimate / (1 + model.memory_check_margin) / measured_mib
    low, high = _memory_estimate.CALIBRATION_BAND
    assert low <= ratio <= high
