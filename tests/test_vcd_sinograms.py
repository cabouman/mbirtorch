"""These tests check the sinogram arrays that the VCD loop holds on the devices.

The hand-written kernels store a sinogram in their own order, which :class:`KernelOrder`
describes.  The tests compare results in this order with results in the usual order.  On the
CPU, they use the torch projection functions, which a small wrapper lets accept this order.
"""

import functools
import inspect
import itertools
import types
import weakref

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import mbirtorch
from mbirtorch import (_memory_estimate, _sharding, _utils, projectors, tomography_model,
                       triton_cone, triton_multiaxis)
from mbirtorch.cone_beam import _cone_back_view_batch, _cone_forward_view_batch
from mbirtorch.multiaxis_parallel import (_multiaxis_back_view_batch,
                                          _multiaxis_forward_view_batch)
from mbirtorch.parallel_beam import _parallel_back_view_batch, _parallel_forward_view_batch
from mbirtorch.projectors import KernelOrder, Projectors
from mbirtorch.triton_cone import (_cone_back_view_batch_triton, _cone_forward_view_batch_triton,
                                   _cone_kernel_order)
from mbirtorch.triton_multiaxis import (_multiaxis_back_view_batch_triton,
                                        _multiaxis_forward_view_batch_triton,
                                        _multiaxis_kernel_order)
from mbirtorch.triton_parallel import _parallel_kernel_order

DEVICES = [
    pytest.param(['cpu'], id='cpu'),
    pytest.param(['cpu'] * 2, id='two cpu shards'),
    pytest.param(['cuda:0'], id='one gpu', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='needs a CUDA device')),
    pytest.param(['cuda:0', 'cuda:1'], id='two gpus', marks=pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason='needs two CUDA devices')),
]


MAX_ADDED_ROWS = Projectors.MAX_ADDED_ROWS


@pytest.fixture(autouse=True)
def order_of_the_kernels_for_small_detectors(monkeypatch):
    """The detectors of these tests have few rows, so mbirtorch would keep the usual order.  This
    fixture removes the limit on the additional rows."""
    monkeypatch.setattr(Projectors, 'MAX_ADDED_ROWS', np.inf)


def _with_kernel_order(forward, back, kernel_order_function):
    """This function wraps the two torch projection functions of a geometry.  The new functions
    accept the same orders as the hand-written kernels of this geometry."""
    def forward_with_kernel_order(values, pixel_indices, view_params, accumulate_into=None,
                                  kernel_order=None, replace=False, **args):
        block = forward(values, pixel_indices, view_params, **args)
        if accumulate_into is None:
            return block
        if replace:
            accumulate_into.zero_()
        kernel_order.usual_view(accumulate_into).add_(block)
        return accumulate_into

    def back_with_kernel_order(sinogram, pixel_indices, view_params, kernel_order=None, **args):
        if kernel_order is not None:
            assert not any(rows.any() for rows in kernel_order.rows_of_zeros(sinogram))
            sinogram = kernel_order.usual_view(sinogram)
            if back is _parallel_back_view_batch:
                # In ordinary parallel beam, the slices are the detector rows.
                start, count = args.pop('slice_start'), args.pop('band_slices')
                sinogram = sinogram[:, start:None if count is None else start + count]
        return back(sinogram, pixel_indices, view_params, **args)

    for function in (forward_with_kernel_order, back_with_kernel_order):
        function._kernel_order = kernel_order_function
        function._mbirtorch_no_compile = True
    # Only the kernel of ordinary parallel beam can replace the values of the output.
    forward_with_kernel_order._can_replace = forward is _parallel_forward_view_batch
    return forward_with_kernel_order, back_with_kernel_order


FUNCTIONS = {
    'cone': _with_kernel_order(_cone_forward_view_batch, _cone_back_view_batch,
                               _cone_kernel_order),
    'multiaxis': _with_kernel_order(_multiaxis_forward_view_batch, _multiaxis_back_view_batch,
                                    _multiaxis_kernel_order),
    'parallel': _with_kernel_order(_parallel_forward_view_batch, _parallel_back_view_batch,
                                   _parallel_kernel_order)}


def _small_model(shape=(9, 7, 8), devices=('cpu',), geometry='cone',
                 model_class=mbirtorch.ParallelBeamModel):
    """This function returns a small model whose recons use 1, 4, and 8 subsets."""
    angles = np.linspace(0, 2 * np.pi, shape[0], endpoint=False)
    if geometry == 'cone':
        model = mbirtorch.ConeBeamModel(shape, angles, source_detector_dist=4 * shape[2],
                                        source_iso_dist=2 * shape[2], compile_mode='off')
    elif geometry == 'multiaxis':
        elevations = np.linspace(-0.4, 0.4, shape[0])
        model = mbirtorch.MultiAxisParallelModel(shape, np.stack([angles, elevations], axis=1),
                                                 compile_mode='off')
    else:
        model = model_class(shape, angles, compile_mode='off')
    if devices[0] == 'cpu':
        model._view_batch_bodies = lambda: FUNCTIONS[geometry]
    # On several devices, a projection then needs several batches of pixels or bands of slices.
    model.forward_project_pixel_batch, model.back_project_slice_band = 9, 3
    model.configure_devices(devices=list(devices))
    model.set_params(no_warning=True, verbose=0, granularity=[1, 4, 8],
                     partition_sequence=[0, 1, 2, 2])
    return model


def _tensors(array):
    return array.tensors if isinstance(array, _sharding.Shards) else [array]


def _rel_max(out, ref):
    return float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))


# ── the projections in the order of the kernels ──────────────────────────────
@pytest.mark.parametrize('devices', DEVICES)
@pytest.mark.parametrize('view_batch_size', [None, 4])
@pytest.mark.parametrize('geometry,num_rows,stored_rows', [
    # The back kernels of cone beam and of multiaxis parallel beam need three rows of zeros on
    # each side of the detector rows.  They store 16 rows before the first detector row.
    ('cone', 7, 32), ('cone', 16, 48), ('cone', 136, 160),
    ('multiaxis', 7, 32), ('multiaxis', 136, 160),
    # The kernels of ordinary parallel beam only need a multiple of 16 rows.
    ('parallel', 7, 16), ('parallel', 16, 16), ('parallel', 136, 144)])
def test_projections_accept_the_order_of_the_kernels(geometry, num_rows, stored_rows,
                                                     view_batch_size, devices):
    shape = (9, num_rows, 8)
    model = _small_model(shape, devices, geometry)
    # With several batches, a write beyond the views of one batch changes the views of another.
    model.view_batch_size = view_batch_size
    kernel_order = model.projector_functions.kernel_order()
    indices = model.full_indices_device()
    generator = torch.Generator().manual_seed(0)

    sinogram = model._shard_sinogram(torch.rand(shape, generator=generator))
    stored = _sharding.on_each_tensor(kernel_order.stored_copy, sinogram)
    usual = model._gather_recon(model.sparse_back_project(sinogram, indices))
    new = model._gather_recon(
        model.sparse_back_project(stored, indices, kernel_order=kernel_order))
    assert np.array_equal(new, usual)

    num_slices = model.get_params('recon_shape')[2]
    values = model._shard_recon(torch.rand((len(indices), num_slices), generator=generator))
    usual = model._gather_sinogram(model.sparse_forward_project(values, indices))
    stored = model.sparse_forward_project(values, indices, kernel_order=kernel_order)
    for tensor in _tensors(stored):
        assert tensor.shape[1:] == (8, stored_rows)
        assert not any(rows.any() for rows in kernel_order.rows_of_zeros(tensor))
    new = model._gather_sinogram(_sharding.on_each_tensor(kernel_order.usual_view, stored))
    assert _rel_max(new, usual) <= 1e-5


def test_view_batches_in_the_order_of_the_kernels_have_equal_size():
    # The output exists during every batch.  A batch of 8 views and a batch of 2 views would then
    # need more memory than two batches of 5 views.
    model, batch_sizes = _small_model((10, 7, 8)), []
    forward, back = FUNCTIONS['cone']

    def recording_forward(values, pixel_indices, view_params, **kwargs):
        batch_sizes.append(len(view_params))
        return forward(values, pixel_indices, view_params, **kwargs)
    recording_forward._kernel_order = _cone_kernel_order
    recording_forward._mbirtorch_no_compile = True
    model._view_batch_bodies = lambda: (recording_forward, back)
    model.view_batch_size = 8
    model.create_projectors()
    kernel_order = model.projector_functions.kernel_order()
    indices = model.full_indices_device()
    values = torch.rand((len(indices), model.get_params('recon_shape')[2]),
                        generator=torch.Generator().manual_seed(0))

    stored = model.sparse_forward_project(values, indices, kernel_order=kernel_order)
    assert batch_sizes == [5, 5]
    usual = model.sparse_forward_project(values, indices)
    assert _rel_max(kernel_order.usual_view(stored).numpy(), usual.numpy()) <= 1e-5


# ── the 32-bit indices of the cone and multiaxis kernels ─────────────────────
@pytest.mark.parametrize('num_rows', [128, 1024])
@pytest.mark.parametrize('kernel', [
    _cone_forward_view_batch_triton, _cone_back_view_batch_triton,
    _multiaxis_forward_view_batch_triton, _multiaxis_back_view_batch_triton])
def test_memory_limit_of_a_batch_allows_32_bit_indices(kernel, num_rows):
    # One view of this detector has 2**24 values, so 128 views have 2**31 values.  This test fails
    # if someone raises VIEW_BATCH_TRANSIENT_BUDGET_BYTES too far.
    num_channels, radius = 2**24 // num_rows, 1
    args = {'num_rows_r': num_rows, 'num_channels': num_channels, 'det_row_radius': radius}
    num_views, _ = _small_model().projector_functions.view_batch_bytes(kernel, 1, num_rows, args)
    stored_rows = kernel._kernel_order(num_rows, num_channels, radius).stored_rows
    assert stored_rows <= (1 + MAX_ADDED_ROWS) * num_rows
    _utils.check_int32_indices(num_views, 1, num_channels * stored_rows)


def test_batch_with_too_many_values_for_32_bit_indices():
    _utils.check_int32_indices(1, num_pixels=2**31 - 1, view_values=2**31 - 1)
    for num_pixels, view_values in ((2**30, 1), (1, 2**30)):
        with pytest.raises(ValueError, match='32-bit indices'):
            _utils.check_int32_indices(2, num_pixels, view_values)


@pytest.mark.parametrize('geometry,module,forward,back', [
    ('cone', triton_cone, _cone_forward_view_batch_triton, _cone_back_view_batch_triton),
    ('multiaxis', triton_multiaxis, _multiaxis_forward_view_batch_triton,
     _multiaxis_back_view_batch_triton)])
def test_kernels_refuse_a_batch_with_too_many_values(geometry, module, forward, back, monkeypatch):
    # The wrappers raise the error before they launch a kernel, so this test needs no GPU.  It
    # lowers the limit, because a batch that exceeds the real limit needs 8 GiB.
    monkeypatch.setattr(module, 'triton', module.triton or object())
    monkeypatch.setattr(_utils, 'MAX_BATCH_VALUES', 9 * 7 * 8)
    model = _small_model((9, 7, 8), geometry=geometry)
    indices, args = model.full_indices_device(), model._view_batch_args()
    view_params = model.projector_functions.view_params_array
    values = torch.ones((len(indices), model.get_params('recon_shape')[2]))
    with pytest.raises(ValueError, match='32-bit indices'):
        forward(values, indices, view_params, **args)
    with pytest.raises(ValueError, match='32-bit indices'):
        back(torch.ones((9, 7, 8)), indices, view_params, **args)


# ── the cases in which VCD keeps the usual order ─────────────────────────────
def test_kernel_order_needs_both_kernels():
    # The torch projection functions accept only the usual order.
    model = _small_model()
    model._view_batch_bodies = lambda: (FUNCTIONS['cone'][0], _cone_back_view_batch)
    model.create_projectors()
    assert model.projector_functions.kernel_order() is None


@pytest.mark.parametrize('geometry,num_rows,has_order', [
    ('cone', 1, False), ('cone', 113, False), ('cone', 128, True), ('cone', 1008, True),
    ('parallel', 1, False), ('parallel', 16, True)])
def test_vcd_keeps_the_usual_order_for_few_detector_rows(geometry, num_rows, has_order,
                                                         monkeypatch):
    # For few detector rows, the order of the kernels needs several times as much memory.
    monkeypatch.setattr(Projectors, 'MAX_ADDED_ROWS', MAX_ADDED_ROWS)
    kernel_order = _small_model((9, num_rows, 8),
                                geometry=geometry).projector_functions.kernel_order()
    assert (kernel_order is not None) == has_order


@pytest.mark.parametrize('order_function', [_cone_kernel_order, _multiaxis_kernel_order])
@pytest.mark.parametrize('radius', [0, 1, 2, 7, 8])
@pytest.mark.parametrize('num_rows', [1, 15, 16, 29])
def test_back_kernels_read_only_stored_rows(num_rows, radius, order_function):
    # A back kernel limits the center row to the range from -1 - radius to num_rows + radius.  It
    # reads ``radius`` rows on each side of the center row.
    kernel_order = order_function(num_rows, 8, radius)
    first, last = -1 - 2 * radius, num_rows + 2 * radius
    assert kernel_order.first_row + first >= 0
    assert kernel_order.first_row + last < kernel_order.stored_rows


@pytest.mark.parametrize('row_margin', [1, 3, 17])
@pytest.mark.parametrize('num_rows', [1, 13, 16, 30])
def test_rows_of_zeros_around_the_detector_rows(num_rows, row_margin):
    # The back kernel reads row_margin rows on each side of the detector rows without a test.
    kernel_order = KernelOrder(num_rows, num_channels=2, row_margin=row_margin)
    stored = kernel_order.stored_copy(torch.ones((3, num_rows, 2)))
    assert stored.sum() == 3 * num_rows * 2
    assert min(rows.shape[2] for rows in kernel_order.rows_of_zeros(stored)) >= row_margin
    # The kernels are fastest if these numbers are multiples of 16.
    assert kernel_order.first_row % 16 == kernel_order.stored_rows % 16 == 0


def test_stored_sinogram_behind_a_view():
    kernel_order = KernelOrder(num_rows=7, num_channels=8, row_margin=3)
    sinogram = torch.rand((9, 7, 8))
    stored = kernel_order.stored_copy(sinogram)
    view = kernel_order.usual_view(stored)
    assert torch.equal(view, sinogram)
    # The method finds the memory behind a view of all views and of a block of views.
    assert kernel_order.stored_behind(view).data_ptr() == stored.data_ptr()
    assert torch.equal(kernel_order.stored_behind(view[2:5]), stored[2:5])
    # These arrays have another order or another type.
    assert kernel_order.stored_behind(sinogram) is None
    assert kernel_order.stored_behind(view.double()) is None
    # The rows of zeros of these arrays hold another value.
    for row in (0, -1):
        stored[-1, -1, row] = 1
        assert kernel_order.stored_behind(view) is None
        stored[-1, -1, row] = 0
    with pytest.raises(ValueError, match='expects'):
        kernel_order.stored_copy(sinogram[:, :, :1])


# ── VCD with its sinograms in the order of the kernels ───────────────────────
def _phantom_sinogram_and_weights(shape, geometry='cone'):
    """This function returns a random volume, its sinogram, and random weights."""
    rng = np.random.default_rng(0)
    model = _small_model(shape, geometry=geometry)
    phantom = rng.random(model.get_params('recon_shape'), dtype=np.float32)
    return phantom, model.forward_project(phantom), 0.5 + rng.random(shape, dtype=np.float32)


def _in_both_orders(run, monkeypatch, shape=(9, 7, 8), devices=('cpu',), geometry='cone',
                    **params):
    """This function calls ``run`` with a model whose VCD loop holds its sinograms in the usual
    order, and with a model whose loop holds them in the order of the kernels.  It returns the
    largest relative difference between the arrays in the two results."""
    results = []
    for usual_order in (True, False):
        with monkeypatch.context() as patch:
            if usual_order:
                patch.setattr(Projectors, 'kernel_order', lambda self: None)
            model = _small_model(shape, devices, geometry)
            model.set_params(no_warning=True, **params)
            results.append(run(model))
    return max(_rel_max(new, usual) for usual, new in zip(*results))


def _arrays_of(recon, recon_dict):
    return [recon] + [np.array(recon_dict['recon_params'][name])
                      for name in ('fm_rmse', 'alpha_values')]


OPTIONS = dict(stop_threshold_change_pct=0, print_logs=False, logfile_path=None)


@pytest.mark.parametrize('devices', DEVICES)
@pytest.mark.parametrize('geometry,case', [
    ('cone', 'weighted'), ('cone', 'unweighted'), ('cone', 'positivity'), ('cone', 'prox_map'),
    ('multiaxis', 'weighted'), ('parallel', 'weighted')])
def test_vcd_gives_the_same_recon_in_both_orders(geometry, case, devices, monkeypatch):
    phantom, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8), geometry)

    def run(model):
        rng = np.random.default_rng(5)
        if case == 'prox_map':
            return _arrays_of(*model.prox_map(0.9 * phantom, sinogram, sigma_prox=0.5,
                                              weights=weights, max_iterations=3, rng=rng,
                                              **OPTIONS))
        return _arrays_of(*model.recon(sinogram, weights=None if case == 'unweighted' else weights,
                                       max_iterations=4, rng=rng, **OPTIONS))
    assert _in_both_orders(run, monkeypatch, devices=devices, geometry=geometry,
                           positivity_flag=case == 'positivity') <= 1e-5


def test_vcd_in_the_order_of_the_kernels_with_a_shard_without_views(monkeypatch):
    shape = (3, 7, 8)
    _, sinogram, weights = _phantom_sinogram_and_weights(shape)

    def run(model):
        return _arrays_of(*model.recon(sinogram, weights=weights, max_iterations=4,
                                       rng=np.random.default_rng(5), **OPTIONS))
    assert _in_both_orders(run, monkeypatch, shape, ['cpu'] * 4) <= 1e-5


@pytest.fixture
def copied_sinograms(monkeypatch):
    """This fixture returns a list that gets the shape of every weights array and every error
    sinogram that VCD copies into the order of the kernels.  A projection in the usual order also
    makes copies, but the list does not count them."""
    shapes, stored = [], KernelOrder.stored

    def recording_stored(self, sinogram):
        if self.stored_behind(sinogram) is None:
            shapes.append(tuple(sinogram.shape))
        return stored(self, sinogram)
    monkeypatch.setattr(KernelOrder, 'stored', recording_stored)
    return shapes


@pytest.mark.parametrize('devices', DEVICES)
@pytest.mark.parametrize('geometry', ['cone', 'parallel'])
def test_vcd_loop_copies_no_sinogram(geometry, devices, monkeypatch, copied_sinograms):
    # A projection copies the sinogram if it gets no kernel_order.
    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8), geometry)
    model = _small_model(devices=devices, geometry=geometry)
    iterate, orders = model.vcd_partition_iterator, []

    def recording(project):
        def recording_projection(*args, **kwargs):
            orders.append(kwargs.get('kernel_order'))
            return project(*args, **kwargs)
        return recording_projection

    @functools.wraps(iterate)
    def checking_iterator(*args, **kwargs):
        orders.clear()
        result = iterate(*args, **kwargs)
        assert orders and None not in orders
        return result
    for name in ('sparse_forward_project_view_range', 'sparse_back_project_view_range'):
        monkeypatch.setattr(Projectors, name, recording(getattr(Projectors, name)))
    monkeypatch.setattr(model, 'vcd_partition_iterator', checking_iterator)

    model.recon(sinogram, weights=weights, max_iterations=4, **OPTIONS)
    # Before the loop, the recon copies the weights once on each device.
    assert len(copied_sinograms) == len(devices)


@pytest.mark.parametrize('devices', DEVICES)
def test_vcd_continues_an_earlier_run_without_a_copy(devices, monkeypatch, copied_sinograms):
    # The error sinogram of the earlier run is already in the order of the kernels.  The prepared
    # weights have the usual shape, so each run copies them once on each device.
    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8))

    def run(model):
        sino, sino_weights = model.prepare_sino_for_devices(sinogram, weights)
        copied_sinograms.clear()
        rng = np.random.default_rng(5)
        _, _, _, partitions, sequence, _, _ = model.initialize_recon(
            sino, sino_weights, max_iterations=4, print_logs=False, logfile_path=None, rng=rng)
        recon, _, saved = model._vcd_recon(sino, partitions, sequence[:2], 0, weights=sino_weights,
                                           return_checkpoint=True, rng=rng)
        recon, _ = model._vcd_recon(sino, partitions, sequence[2:], 0, weights=sino_weights,
                                    init_recon=model._gather_recon(recon),
                                    init_error_sinogram=saved['error_sinogram'],
                                    fm_hessian=saved['fm_hessian'], rng=rng)
        in_kernel_order = model.projector_functions.kernel_order() is not None
        assert len(copied_sinograms) == 2 * len(devices) * in_kernel_order
        assert np.array_equal(model._gather_sinogram(sino_weights), weights)
        return [model._gather_recon(recon)]
    assert _in_both_orders(run, monkeypatch, devices=devices) <= 1e-5


@pytest.mark.parametrize('devices', DEVICES)
def test_positivity_frees_the_first_projection_of_an_update(devices, monkeypatch):
    # With the positivity constraint, VCD projects each update twice.
    model = _small_model(devices=devices)
    model.set_params(no_warning=True, positivity_flag=True)
    project, updater = model.sparse_forward_project, model.create_vcd_subset_updater
    projections, alive = [], []

    @functools.wraps(project)
    def recording_projection(*args, **kwargs):
        assert kwargs['kernel_order'] is not None
        alive.append(sum(reference() is not None for reference in projections))
        sinogram = project(*args, **kwargs)
        projections.extend(weakref.ref(tensor) for tensor in _tensors(sinogram))
        return sinogram

    @functools.wraps(updater)
    def recording_updater(*args, **kwargs):
        monkeypatch.setattr(model, 'sparse_forward_project', recording_projection)
        return updater(*args, **kwargs)
    monkeypatch.setattr(model, 'create_vcd_subset_updater', recording_updater)
    sinogram = np.random.default_rng(0).random((9, 7, 8), dtype=np.float32)
    model.recon(sinogram, max_iterations=2, **OPTIONS)
    assert len(alive) == 2 * (1 + 4)            # The two iterations have 1 and 4 subsets.
    assert not any(alive)


@pytest.mark.parametrize('name', ['_forward_project', 'sparse_forward_project',
                                  'sparse_back_project', '_initial_error_state',
                                  'create_vcd_subset_updater', 'vcd_partition_iterator'])
def test_vcd_keeps_the_usual_order_if_a_method_is_replaced(name, copied_sinograms):
    # The new method has the arguments that it had before kernel_order existed.
    parent = getattr(mbirtorch.ParallelBeamModel, name)
    signature = inspect.signature(parent)
    signature = signature.replace(parameters=[
        parameter for key, parameter in signature.parameters.items() if key != 'kernel_order'])

    def method(*args, **kwargs):
        signature.bind(*args, **kwargs)
        return parent(*args, **kwargs)
    method.__signature__ = signature

    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8), 'parallel')
    model = _small_model(geometry='parallel')
    subclass = type('Model', (mbirtorch.ParallelBeamModel,), {name: method})
    models = [model, _small_model(geometry='parallel', model_class=subclass),
              _small_model(geometry='parallel')]
    setattr(models[2], name, types.MethodType(method, models[2]))
    recons = []
    for model in models:
        assert model.projector_functions.kernel_order() is not None
        recon, _ = model.recon(sinogram, weights=weights, max_iterations=3,
                               rng=np.random.default_rng(5), **OPTIONS)
        recons.append(recon)
        # Only the first model copies the weights into the order of the kernels.
        assert len(copied_sinograms) == 1
    assert max(_rel_max(recon, recons[0]) for recon in recons[1:]) <= 1e-5


def test_vcd_runs_for_a_geometry_without_projection_functions():
    # A geometry may replace both projection methods and leave out _view_batch_bodies.
    other = _small_model(geometry='parallel')

    class Model(mbirtorch.ParallelBeamModel):
        _view_batch_bodies = mbirtorch.TomographyModel._view_batch_bodies

        def sparse_forward_project(self, voxel_values, pixel_indices):
            return other.sparse_forward_project(voxel_values, pixel_indices)

        def sparse_back_project(self, sinogram, pixel_indices, coeff_power=1):
            return other.sparse_back_project(sinogram, pixel_indices, coeff_power)

    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8), 'parallel')
    model, recons = _small_model(geometry='parallel', model_class=Model), []
    del model._view_batch_bodies            # _small_model sets these functions on the CPU.
    with pytest.raises(NotImplementedError):
        model.projector_functions
    for m in (model, other):
        sino, prepared_weights = m.prepare_sino_for_devices(sinogram, weights)
        recon, _ = m.recon(sino, weights=prepared_weights, max_iterations=3,
                           rng=np.random.default_rng(5), **OPTIONS)
        recons.append(recon)
    assert _rel_max(*recons) <= 1e-5


# ── the memory of the order of the kernels ───────────────────────────────────
@pytest.fixture
def set_memory(monkeypatch):
    """This fixture returns a function that sets the memory of each device for a weighted recon.
    The memory of a device is enough for both orders, or only for the usual order."""
    def set_memory(model, enough_memory):
        weights = np.ones(model.get_params('sinogram_shape'), dtype=np.float32)
        peaks = [model._estimate_memory(weights=weights, kernel_order=order).per_device_peaks()
                 for order in (None, model.projector_functions.kernel_order())]
        memory = []
        for usual, new, enough in zip(*peaks, enough_memory):
            assert usual < new
            memory.append((1 + model.memory_check_margin)
                          * (new + 1 if enough else (usual + new) / 2))
        memory = itertools.cycle(memory)
        monkeypatch.setattr(_memory_estimate, 'device_budget_bytes', lambda device: next(memory))
    return set_memory


@pytest.mark.parametrize('enough_memory', [[True], [False], [True, True], [True, False]])
def test_vcd_keeps_the_usual_order_if_memory_is_short(enough_memory, set_memory, monkeypatch,
                                                      copied_sinograms):
    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8))
    model = _small_model((9, 7, 8), ['cpu'] * len(enough_memory))
    set_memory(model, enough_memory)
    recon, _ = model.recon(sinogram, weights=weights, max_iterations=2,
                           rng=np.random.default_rng(5), **OPTIONS)
    assert len(copied_sinograms) == (len(enough_memory) if all(enough_memory) else 0)
    monkeypatch.setattr(Projectors, 'kernel_order', lambda self: None)
    expected, _ = model.recon(sinogram, weights=weights, max_iterations=2,
                              rng=np.random.default_rng(5), **OPTIONS)
    assert _rel_max(recon, expected) <= 1e-5


@pytest.mark.parametrize('enough_memory', [True, False])
def test_prepared_weights_need_no_more_memory(enough_memory, set_memory, copied_sinograms):
    # The prepared weights have the usual shape.  A recon copies them only if it uses the order of
    # the kernels.
    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8))
    model, recons = _small_model((9, 7, 8)), []
    set_memory(model, [enough_memory])
    sino, prepared_weights = model.prepare_sino_for_devices(sinogram, weights)
    assert prepared_weights.is_contiguous()
    assert prepared_weights.untyped_storage().nbytes() == weights.nbytes
    assert not copied_sinograms
    for array in (prepared_weights, weights):
        copied_sinograms.clear()
        recon, _ = model.recon(sino, weights=array, max_iterations=2,
                               rng=np.random.default_rng(5), **OPTIONS)
        assert len(copied_sinograms) == enough_memory
        recons.append(recon)
    assert _rel_max(*recons) <= 1e-5
    assert np.array_equal(prepared_weights, weights)


def test_memory_check_subtracts_the_memory_that_the_loop_uses(monkeypatch):
    # The loop uses the memory of the caller's weights and error sinogram only if they are stored
    # in its order.  Only a run that resumes uses the memory of init_recon.
    model = _small_model((9, 7, 8))
    kernel_order, usual = model.projector_functions.kernel_order(), torch.ones((9, 7, 8))
    stored = kernel_order.usual_view(kernel_order.stored_copy(usual))
    recon = torch.ones(model.get_params('recon_shape'))
    monkeypatch.setattr(_memory_estimate, 'bytes_already_on_devices', lambda devices, arrays: [
        sum(4 * array.numel() for array in arrays)])
    for in_order, in_usual_order, arrays in (
            ([stored], [stored], dict(weights=stored)),
            ([], [usual], dict(weights=usual)),
            ([recon], [recon], dict(prox_input=recon)),
            ([], [recon], dict(init_recon=recon)),
            ([recon, stored], [recon, stored],
             dict(init_recon=recon, init_error_sinogram=stored)),
            ([recon], [recon, usual], dict(init_recon=recon, init_error_sinogram=usual))):
        for order, used in ((kernel_order, in_order), (None, in_usual_order)):
            peak = max(model._estimate_memory(kernel_order=order, **arrays).per_device_peaks())
            needed = ((1 + model.memory_check_margin)
                      * (peak - sum(4 * array.numel() for array in used)))
            for memory, enough in ((needed + 1, True), (needed - 1, False)):
                monkeypatch.setattr(_memory_estimate, 'device_budget_bytes',
                                    lambda device: memory)
                if order is None:
                    estimate = model._estimate_memory(**arrays)
                    assert model._layout_capacity(['cpu'], estimate, arrays)[0] == enough
                else:
                    assert (model._vcd_kernel_order(**arrays) is not None) == enough


def test_memory_check_finds_the_arrays_on_the_current_gpu(monkeypatch):
    # On one GPU, a model uses the device 'cuda', and its arrays report the device 'cuda:0'.
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    with FakeTensorMode():
        array = torch.empty((9, 7, 8), device='cuda:0')
    size = 4 * 9 * 7 * 8
    for devices, expected in ((['cuda'], [size]), (['cuda:0', 'cuda:1'], [size, 0]),
                              (['cuda:1'], [0])):
        assert _memory_estimate.bytes_already_on_devices(devices, [array]) == expected


def _loop_terms(estimate, name):
    """This function returns the bytes of one term in the steps of the subset update."""
    return [per_device for phase in estimate.phases if phase.name.startswith('subset')
            for term, per_device in phase.terms if term == name]


def test_memory_estimate_counts_the_stored_rows():
    # The kernels store 32 rows for a detector with 7 rows.
    model = _small_model((9, 7, 8))
    weights = np.ones((9, 7, 8), dtype=np.float32)
    kernel_order = model.projector_functions.kernel_order()
    for order, rows in ((None, 7), (kernel_order, 32)):
        estimate = model._estimate_memory(weights=weights, kernel_order=order)
        for name in ('error sinogram', 'weights', 'weighted error sinogram', 'delta sinogram'):
            terms = _loop_terms(estimate, name)
            assert terms and all(per_device == [9 * rows * 8 * 4] for per_device in terms)


@pytest.mark.parametrize('weighted,line_search,count', [
    (True, '_forward_lin_quad_weighted', 2), (False, '_forward_lin_quad_const', 1)])
def test_memory_estimate_counts_the_temporary_sinograms_of_the_line_search(
        weighted, line_search, count, monkeypatch):
    # The line search holds temporary sinograms if it is not compiled.
    line_search = getattr(tomography_model, line_search)
    failed_compile = {f'{line_search.__module__}.{line_search.__name__}': 'an error'}
    model = _small_model((9, 7, 8))
    weights = np.ones((9, 7, 8), dtype=np.float32) if weighted else None
    for compile_mode, errors, expected in (('off', {}, count), ('auto', {}, 0),
                                           ('auto', failed_compile, count)):
        model.compile_mode = compile_mode
        monkeypatch.setattr(projectors, '_COMPILE_ERRORS', errors)
        for order in (None, model.projector_functions.kernel_order()):
            terms = _loop_terms(model._estimate_memory(weights=weights, kernel_order=order),
                                'temporary sinograms')
            # The estimate for the usual order leaves them out.
            assert bool(terms) == (order is not None and expected > 0)
            assert all(per_device == [expected * 9 * 32 * 8 * 4] for per_device in terms)


@pytest.mark.parametrize('enough_memory,rows', [(True, 32), (False, 7)])
def test_calibration_reports_the_estimate_for_the_order_of_the_loop(enough_memory, rows,
                                                                    set_memory, monkeypatch):
    estimates = []
    monkeypatch.setenv(_memory_estimate.CALIBRATION_ENV_VAR, '1')
    monkeypatch.setattr(_memory_estimate, 'calibration_report',
                        lambda estimate, devices: estimates.append(estimate) or [])
    _, sinogram, weights = _phantom_sinogram_and_weights((9, 7, 8))
    model = _small_model((9, 7, 8))
    set_memory(model, [enough_memory])
    model.recon(sinogram, weights=weights, max_iterations=2, **OPTIONS)
    terms = _loop_terms(estimates[-1], 'delta sinogram')
    assert terms and all(per_device == [9 * rows * 8 * 4] for per_device in terms)


# ── the array of ones of an unweighted reconstruction ────────────────────────
@pytest.mark.parametrize('num_devices', [1, 2])
def test_unweighted_recon_releases_its_array_of_ones(num_devices, monkeypatch):
    # An unweighted reconstruction needs the array of ones only for the Hessian diagonal.
    model = _small_model(devices=['cpu'] * num_devices)
    references, alive = [], []
    make_ones, iterate = model._sino_ones_device_form, model.vcd_partition_iterator

    def recording_ones(*args, **kwargs):
        ones = make_ones(*args, **kwargs)
        references.append(weakref.ref(ones))
        return ones

    @functools.wraps(iterate)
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
    model = _small_model()
    for weights, expected in ((None, False), (np.ones((9, 7, 8), dtype=np.float32), True)):
        loop_terms = _loop_terms(model._estimate_memory(weights=weights), 'weights')
        assert loop_terms
        assert all(any(per_device) == expected for per_device in loop_terms)
