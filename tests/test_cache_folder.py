"""These tests check the warning for a cache folder that does not support file locks.  Torch cannot
compile there, and mbirtorch then runs without compilation."""

import errno
import warnings

import pytest
import torch

from mbirtorch import projectors

fcntl = pytest.importorskip('fcntl')


@pytest.fixture
def run_two_functions(monkeypatch, tmp_path):
    """This fixture returns a function that runs two torch functions while each compilation fails.
    It returns the messages of the warnings."""
    def failing_compile(fn):
        def compiled(*args):
            raise RuntimeError('The compilation failed.')
        return compiled

    monkeypatch.setattr(torch, 'compile', failing_compile)
    monkeypatch.setattr(projectors, '_COMPILE_CACHE', {})
    monkeypatch.setattr(projectors, '_COMPILE_ERRORS', {})
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path))
    projectors._warn_if_cache_folder_has_no_locks.cache_clear()

    def run():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for fn in (lambda x: x + 1, lambda x: 2 * x):
                x = torch.ones(3)
                assert torch.equal(projectors.maybe_compile(fn, enabled=True)(x), fn(x))
        return [str(w.message) for w in caught]

    yield run
    projectors._warn_if_cache_folder_has_no_locks.cache_clear()


def test_folder_without_file_locks_gives_one_warning(run_two_functions, monkeypatch, tmp_path):
    def flock(file, operation):
        raise OSError(errno.ENOLCK, 'No locks available')

    monkeypatch.setattr(fcntl, 'flock', flock)
    messages = run_two_functions()
    assert len(messages) == 1
    assert str(tmp_path) in messages[0] and 'TORCHINDUCTOR_CACHE_DIR' in messages[0]


def test_folder_with_file_locks_gives_no_warning(run_two_functions):
    assert run_two_functions() == []
