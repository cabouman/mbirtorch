"""These tests check the sinogram arrays that the VCD loop holds on the devices.

The hand-written kernels store a sinogram in their own order, which :class:`KernelOrder`
describes.  The tests compare results in this order with results in the usual order.  On the
CPU, they use the torch projection functions, which a small wrapper lets accept this order.
"""

import weakref

import numpy as np
import pytest
import torch

import mbirtorch
from mbirtorch import _sharding
from mbirtorch.cone_beam import _cone_back_view_batch, _cone_forward_view_batch

DEVICES = [
    pytest.param(['cpu'], id='cpu'),
    pytest.param(['cpu'] * 2, id='two cpu shards'),
    pytest.param(['cuda:0'], id='one gpu', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='needs a CUDA device')),
    pytest.param(['cuda:0', 'cuda:1'], id='two gpus', marks=pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason='needs two CUDA devices')),
]


def _forward_with_kernel_order(values, pixel_indices, view_params, accumulate_into=None,
                               kernel_order=None, **args):
    """This torch projection function accepts the same orders as the forward kernel."""
    block = _cone_forward_view_batch(values, pixel_indices, view_params, **args)
    if accumulate_into is None:
        return block
    kernel_order.usual_view(accumulate_into).add_(block)
    return accumulate_into


def _back_with_kernel_order(sinogram, pixel_indices, view_params, kernel_order=None, **args):
    """This torch projection function accepts the same orders as the back kernel."""
    if kernel_order is not None:
        assert not sinogram[:, :, kernel_order.num_rows:].any()
        sinogram = kernel_order.usual_view(sinogram)
    return _cone_back_view_batch(sinogram, pixel_indices, view_params, **args)


for _function in (_forward_with_kernel_order, _back_with_kernel_order):
    _function._accepts_kernel_order = True
    _function._mbirtorch_no_compile = True


def _cone_model(shape=(9, 7, 8), devices=('cpu',)):
    """This function returns a small cone beam model whose recons use 1, 4, and 8 subsets."""
    angles = np.linspace(0, 2 * np.pi, shape[0], endpoint=False)
    model = mbirtorch.ConeBeamModel(shape, angles, source_detector_dist=4 * shape[2],
                                    source_iso_dist=2 * shape[2], compile_mode='off')
    if devices[0] == 'cpu':
        model._view_batch_bodies = lambda: (_forward_with_kernel_order, _back_with_kernel_order)
    model.configure_devices(devices=list(devices))
    model.set_params(no_warning=True, verbose=0, granularity=[1, 4, 8],
                     partition_sequence=[0, 1, 2, 2])
    return model


def _on_each_tensor(function, array):
    """This function applies ``function`` to a tensor, or to every tensor of a Shards."""
    if isinstance(array, _sharding.Shards):
        return _sharding.Shards([function(t) for t in array.tensors], array.placement)
    return function(array)


def _tensors(array):
    return array.tensors if isinstance(array, _sharding.Shards) else [array]


def _rel_max(out, ref):
    return float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))


# ── the projections in the order of the kernels ──────────────────────────────
@pytest.mark.parametrize('devices', DEVICES)
@pytest.mark.parametrize('num_rows', [7, 16, 136])
def test_projections_accept_the_order_of_the_kernels(num_rows, devices):
    # The kernels store 16 rows for a detector with 7 or 16 rows, and 144 rows for 136 rows.
    shape = (9, num_rows, 8)
    model = _cone_model(shape, devices)
    kernel_order = model.projector_functions.kernel_order()
    indices = model.full_indices_device()
    generator = torch.Generator().manual_seed(0)

    sinogram = model._shard_sinogram(torch.rand(shape, generator=generator))
    stored = _on_each_tensor(kernel_order.stored_copy, sinogram)
    usual = model._gather_recon(model.sparse_back_project(sinogram, indices))
    new = model._gather_recon(
        model.sparse_back_project(stored, indices, kernel_order=kernel_order))
    assert np.array_equal(new, usual)

    num_slices = model.get_params('recon_shape')[2]
    values = model._shard_recon(torch.rand((len(indices), num_slices), generator=generator))
    usual = model._gather_sinogram(model.sparse_forward_project(values, indices))
    stored = model.sparse_forward_project(values, indices, kernel_order=kernel_order)
    for tensor in _tensors(stored):
        assert tensor.shape[1:] == (8, 16 if num_rows < 17 else 144)
        assert not tensor[:, :, num_rows:].any()
    new = model._gather_sinogram(_on_each_tensor(kernel_order.usual_view, stored))
    assert _rel_max(new, usual) <= 1e-5


def test_kernel_order_needs_both_kernels():
    # The torch projection functions accept only the usual order.
    model = _cone_model()
    model._view_batch_bodies = lambda: (_forward_with_kernel_order, _cone_back_view_batch)
    model.create_projectors()
    assert model.projector_functions.kernel_order() is None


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
