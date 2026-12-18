"""Tests that ``dehydrate`` gives the same result for a numpy array and a torch tensor, and that a tensor is not
copied to the host."""
import warnings

import numpy as np
import pytest
import torch

import mbirtorch.hsnt as hsnt
import mbirtorch.hsnt.denoise as denoise
from test_hsnt_solvers import _sphere_problem

N = 32
RANK = 3
ROUNDING_RTOL = 1e-4                                    # a GPU solve or a different exp rounds differently
LOW_DOSE = 3.0                                          # counts per bin low enough for the rank estimate to average pixels

pytestmark = pytest.mark.usefixtures("one_torch_thread")


@pytest.fixture(scope="module")
def spheres():
    """The three-sphere transmission image, with shape (N, N, bins)."""
    return _sphere_problem("cpu", n=N, dose=100.0).numpy().reshape(N, N, -1)


def _dehydrate(data, *args, **kwargs):
    """Runs dehydrate on the CPU and returns W, H, and the package's warnings.  It leaves out torch's warnings, which
    torch gives only once per process."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        W, H = hsnt.dehydrate(data, *args, verbose=0, device="cpu", **kwargs)
    return W, H, sorted(str(w.message) for w in caught if "torch" not in str(w.message).lower())


def _assert_same(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("kwargs", [dict(), dict(mode="stream")], ids=["full", "stream"])
def test_a_tensor_and_an_array_give_the_same_fit(spheres, kwargs):
    _assert_same(_dehydrate(spheres, "transmission", RANK, **kwargs),
                 _dehydrate(torch.from_numpy(spheres), "transmission", RANK, **kwargs))


def test_a_tensor_and_an_array_give_the_same_fit_with_a_mask(spheres):
    yy, xx = np.mgrid[:N, :N]
    mask = (yy - N / 2) ** 2 + (xx - N / 2) ** 2 < (0.45 * N) ** 2
    _assert_same(_dehydrate(spheres, "transmission", RANK, sample_mask=mask),
                 _dehydrate(torch.from_numpy(spheres), "transmission", RANK, sample_mask=mask))


def test_a_tensor_and_an_array_give_the_same_fit_for_a_given_basis(spheres):
    H = _dehydrate(spheres, "transmission", RANK)[1]
    _assert_same(_dehydrate(spheres, "transmission", spectra=H),
                 _dehydrate(torch.from_numpy(spheres), "transmission", spectra=H))


def test_a_tensor_is_cleaned_like_an_array_and_left_unchanged(spheres):
    dirty = spheres.copy()
    dirty[0, 0, :3] = (np.nan, np.inf, -0.5)
    tensor = torch.from_numpy(dirty.copy())
    _assert_same(_dehydrate(dirty, "transmission", RANK), _dehydrate(tensor, "transmission", RANK))
    np.testing.assert_array_equal(tensor.numpy(), dirty)


def test_a_tensor_is_cleaned_with_one_copy():
    """The tensor cleaning gives the numpy cleaning's values and fractions, and it leaves clean data uncopied."""
    rng = np.random.default_rng(3)
    T = rng.uniform(-0.2, 1.0, (50, 40)).astype(np.float32)
    T.flat[rng.choice(T.size, 30, replace=False)] = np.random.default_rng(4).choice([np.nan, np.inf, -np.inf], 30)
    ref = T.copy()
    info_ref = denoise._clean_transmission(ref)
    tensor = torch.from_numpy(T.copy())
    out, info = denoise._clean_transmission_tensor(tensor)
    np.testing.assert_array_equal(out.numpy(), ref)
    np.testing.assert_array_equal(tensor.numpy(), T)
    assert info == pytest.approx(info_ref)
    clean = torch.rand(10, 4)
    assert denoise._clean_transmission_tensor(clean)[0] is clean


class _MpsStandIn:
    """A stand-in for a tensor on an MPS device, which this machine may not have."""
    device = torch.device("mps")

    def cpu(self):
        return "moved to the host"


def test_a_tensor_on_mps_is_moved_to_the_host(spheres, monkeypatch):
    """MPS has no float64, so a tensor on MPS is moved to host memory: the data and the open beam."""
    import mbirtorch.hsnt._device as device
    assert device._off_mps(_MpsStandIn()) == "moved to the host"
    cpu_tensor = torch.zeros(3)
    assert device._off_mps(cpu_tensor) is cpu_tensor
    seen = []

    def record(t):
        seen.append(tuple(t.shape))
        return t
    monkeypatch.setattr(device, "_off_mps", record)
    open_beam = torch.ones(spheres.shape[-1])
    _dehydrate(torch.from_numpy(spheres), "transmission", RANK, open_beam_per_bin=open_beam, max_steps=5)
    assert seen == [spheres.shape, tuple(open_beam.shape)]


def test_a_data_tensor_on_the_device_is_counted_once_in_the_memory_plan(monkeypatch):
    """The memory that a data tensor on the solve's device holds counts as available to the solve."""
    import mbirtorch.hsnt._fit as fit
    P, K = 4096, 100
    T = torch.ones(P, K)
    assert fit._resident_bytes(T, "cpu") == T.numel() * 4 and fit._resident_bytes(T.numpy(), "cpu") == 0
    need = P * K * fit._BYTES_PER_ENTRY["eager"]["mle"] + fit._FIXED_BYTES
    budget = int(need / fit._FULL_SHARE) - T.numel() * 4          # the data take this much of the free memory
    monkeypatch.setattr(fit, "_device_memory", lambda device: (budget, budget, "cpu", ""))
    assert fit._plan(P, K, "cpu", compile_mode="off")[0] == "stream"
    assert fit._plan(P, K, "cpu", compile_mode="off", resident_bytes=fit._resident_bytes(T, "cpu"))[0] == "full"


def test_attenuation_from_a_tensor_matches_an_array(spheres):
    """numpy and torch may round exp differently in the last bit, so the fits agree to rounding."""
    with np.errstate(divide="ignore"):                  # zero counts give an infinite attenuation
        A = -np.log(spheres)
    W0, H0, _ = _dehydrate(A, "attenuation", RANK)
    W1, H1, _ = _dehydrate(torch.from_numpy(A), "attenuation", RANK)
    np.testing.assert_allclose(W1 @ H1, W0 @ H0, rtol=ROUNDING_RTOL, atol=ROUNDING_RTOL)


def test_a_tensor_and_an_array_give_the_same_fit_with_an_open_beam(spheres):
    open_beam = np.geomspace(20.0, 200.0, spheres.shape[-1])
    _assert_same(_dehydrate(spheres, "transmission", RANK, open_beam_per_bin=open_beam),
                 _dehydrate(torch.from_numpy(spheres), "transmission", RANK, open_beam_per_bin=open_beam))


@pytest.mark.parametrize("rank", [RANK, None], ids=["rank_given", "rank_estimated"])
def test_a_tensor_is_not_copied_to_the_host(spheres, monkeypatch, rank):
    """No tensor as large as the data is moved to the host or turned into a numpy array, also in the rank
    estimate."""
    def no_tensor(array):
        assert not torch.is_tensor(array), "dehydrate copied the tensor data to the host"
        return np.asarray(array)

    def small_only(method):
        def checked(self, *args, **kwargs):
            assert self.numel() < spheres.size, "dehydrate copied the tensor data to the host"
            return method(self, *args, **kwargs)
        return checked
    monkeypatch.setattr(denoise, "_to_host", no_tensor)
    monkeypatch.setattr(torch.Tensor, "cpu", small_only(torch.Tensor.cpu))
    monkeypatch.setattr(torch.Tensor, "numpy", small_only(torch.Tensor.numpy))
    _dehydrate(torch.from_numpy(spheres), "transmission", rank)


@pytest.mark.parametrize("kwargs", [dict(), dict(mode="stream")], ids=["full", "stream"])
def test_a_tensor_and_an_array_give_the_same_fit_at_low_counts(kwargs):
    """At 3 counts per bin the rank estimate averages blocks of pixels.  A tensor is averaged on its device, and it
    gives the same rank and the same fit as a numpy array."""
    from mbirtorch.hsnt.rank import _pool_pixels
    T = _sphere_problem("cpu", n=N, dose=LOW_DOSE).numpy().reshape(N, N, -1)
    flat, shape = T.reshape(N * N, -1), (1, N, N)
    np.testing.assert_array_equal(_pool_pixels(torch.from_numpy(flat), shape, 4).numpy(), _pool_pixels(flat, shape, 4))
    _assert_same(_dehydrate(T, "transmission", **kwargs), _dehydrate(torch.from_numpy(T), "transmission", **kwargs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_gpu_tensor_matches_an_array_on_the_gpu(spheres):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W0, H0 = hsnt.dehydrate(spheres, "transmission", RANK, verbose=0, device="cuda")
        W1, H1 = hsnt.dehydrate(torch.from_numpy(spheres).cuda(), "transmission", RANK, verbose=0, device="cuda")
    np.testing.assert_allclose(W1 @ H1, W0 @ H0, rtol=ROUNDING_RTOL, atol=ROUNDING_RTOL)
