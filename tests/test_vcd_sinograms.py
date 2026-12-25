"""These tests check the sinogram arrays that the VCD loop holds on the devices."""

import weakref

import numpy as np
import pytest
import torch

import mbirtorch


def _cone_model(shape=(9, 7, 8), devices=('cpu',)):
    """This function returns a small cone beam model whose recons use 1, 4, and 8 subsets."""
    angles = np.linspace(0, 2 * np.pi, shape[0], endpoint=False)
    model = mbirtorch.ConeBeamModel(shape, angles, source_detector_dist=4 * shape[2],
                                    source_iso_dist=2 * shape[2], compile_mode='off')
    model.configure_devices(devices=list(devices))
    model.set_params(no_warning=True, verbose=0, granularity=[1, 4, 8],
                     partition_sequence=[0, 1, 2, 2])
    return model


# ── the array of ones of an unweighted reconstruction ────────────────────────
@pytest.mark.parametrize('num_devices', [1, 2])
def test_unweighted_recon_releases_its_array_of_ones(num_devices, monkeypatch):
    # An unweighted reconstruction needs the array of ones only for the Hessian diagonal.
    model = _cone_model(devices=['cpu'] * num_devices)
    references, alive = [], []
    make_ones, iterate = model._sino_ones_device_form, model.vcd_partition_iterator

    def recording_ones(*args, **kwargs):
        ones = make_ones(*args, **kwargs)
        references.append(weakref.ref(ones))
        return ones

    def recording_iterator(*args, **kwargs):
        alive.append(sum(reference() is not None for reference in references))
        return iterate(*args, **kwargs)
    monkeypatch.setattr(model, '_sino_ones_device_form', recording_ones)
    monkeypatch.setattr(model, 'vcd_partition_iterator', recording_iterator)

    sinogram = np.random.default_rng(0).random((9, 7, 8), dtype=np.float32)
    model.recon(sinogram, max_iterations=2, stop_threshold_change_pct=0, print_logs=False)
    assert len(references) == 1
    assert alive == [0, 0]


def test_memory_estimate_counts_no_weights_in_an_unweighted_loop():
    model = _cone_model()
    for weights, expected in ((None, False), (np.ones((9, 7, 8), dtype=np.float32), True)):
        estimate = model._estimate_memory(devices=[torch.device('cpu')], workload='recon',
                                          weights=weights)
        loop_terms = [dict(phase.terms)['weights'] for phase in estimate.phases
                      if phase.name.startswith('subset')]
        assert loop_terms
        assert all(any(per_device) == expected for per_device in loop_terms)
