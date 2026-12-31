"""These tests check the choice of the folder for compiled code and the deletion of old code.  Torch
can compile only in a folder that supports file locks."""

import errno
import os
import time
import warnings

import pytest
import torch

from mbirtorch import _cache_folder, projectors

HOUR = 3600
DAY = 24 * HOUR
TORCH_HASH = 'a' * 52
TRITON_HASH = 'A' * 52


@pytest.fixture
def folders(monkeypatch, tmp_path):
    """This fixture returns the four folders that mbirtorch tries, in the same order.  All of them
    are inside ``tmp_path``."""
    for name in ('home', 'scratch', 'tmp'):
        (tmp_path / name).mkdir()
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path / 'user'))
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path / 'triton'))
    monkeypatch.setattr(os.path, 'expanduser',
                        lambda path: path.replace('~', str(tmp_path / 'home')))
    monkeypatch.setenv('SCRATCH', str(tmp_path / 'scratch'))
    monkeypatch.setattr(_cache_folder.tempfile, 'tempdir', str(tmp_path / 'tmp'))
    return [tmp_path / 'user', tmp_path / 'home/.mbirtorch/torch_cache',
            tmp_path / 'scratch/.mbirtorch/torch_cache',
            tmp_path / f'tmp/mbirtorch_torch_cache_{os.getuid()}']


@pytest.mark.parametrize('num_unusable', [0, 1, 2, 3])
def test_first_usable_folder_is_chosen(folders, num_unusable, capsys):
    for folder in folders[:num_unusable]:
        folder.parent.mkdir(exist_ok=True)
        folder.write_text('A file at this path prevents the use of the folder.')
    _cache_folder._choose_torch_folder()
    chosen = str(folders[num_unusable])
    assert os.environ['TORCHINDUCTOR_CACHE_DIR'] == chosen
    message = capsys.readouterr().err
    if num_unusable == 0:
        assert message == ''
    else:
        assert message.count('\n') == 1 and str(folders[0]) in message and chosen in message


def test_no_file_locks_gives_one_warning_and_no_compilation(folders, monkeypatch):
    def flock(file, operation):
        raise OSError(errno.ENOLCK, 'No locks available')

    def failing_compile(fn):
        def compiled(*args):
            raise RuntimeError('The compilation failed.')
        return compiled

    monkeypatch.setattr(pytest.importorskip('fcntl'), 'flock', flock)
    monkeypatch.setattr(torch, 'compile', failing_compile)
    monkeypatch.setattr(projectors, '_COMPILE_CACHE', {})
    monkeypatch.setattr(projectors, '_COMPILE_ERRORS', {})
    monkeypatch.setattr(_cache_folder.atexit, 'register', lambda fn: None)
    _cache_folder.prepare_cache_folder.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for fn in (lambda x: x + 1, lambda x: 2 * x):
            x = torch.ones(3)
            assert torch.equal(projectors.maybe_compile(fn, enabled=True)(x), fn(x))
    _cache_folder.prepare_cache_folder.cache_clear()
    assert len(caught) == 1
    assert all(str(folder) in str(caught[0].message) for folder in folders)


def make_file(path, age, num_bytes=1000):
    """This function writes a file that was last used ``age`` seconds ago."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(num_bytes))
    os.utime(path, (time.time() - age, time.time() - 100 * DAY))
    return path


def test_old_compiled_code_is_deleted(folders, monkeypatch):
    monkeypatch.setattr(_cache_folder, 'MAX_FOLDER_BYTES', 2500)
    torch_folder, triton_folder = folders[0], folders[0].parent / 'triton'
    ages = {'b': HOUR, 'c': 47 * HOUR, 'd': 3 * DAY, 'e': 4 * DAY, 'f': 31 * DAY}
    code = {c: make_file(torch_folder / 'aa' / f'{c}{TORCH_HASH[1:]}.py', age)
            for c, age in ages.items()}
    entry = make_file(torch_folder / 'fxgraph/aa' / TORCH_HASH / TORCH_HASH, 31 * DAY)
    other_files = [make_file(torch_folder / name, 31 * DAY)
                   for name in ('notes.txt', 'aa/notes.txt', f'data/{TORCH_HASH}.py')]
    # Triton needs all files of a kernel, so the last use of any file counts for the whole kernel.
    old_kernel, used_kernel = triton_folder / TRITON_HASH, triton_folder / ('B' + TRITON_HASH[1:])
    for kernel, age in ((old_kernel, 31 * DAY), (used_kernel, HOUR)):
        make_file(kernel / 'kernel.cubin', 31 * DAY)
        make_file(kernel / 'kernel.json', age)

    _cache_folder.clean_cache_folders()
    # The files b, c, and d hold more than the limit, but b and c were used in the last 48 hours.
    assert {c for c, path in code.items() if path.exists()} == {'b', 'c'}
    assert not entry.parent.exists()
    assert all(path.exists() for path in other_files)
    assert not old_kernel.exists() and len(list(used_kernel.iterdir())) == 2

    # The next cleaning happens after a day.
    make_file(code['f'], 31 * DAY)
    _cache_folder.clean_cache_folders()
    assert code['f'].exists()
    marker = torch_folder / _cache_folder.CLEANING_MARKER
    os.utime(marker, (time.time() - 25 * HOUR,) * 2)
    _cache_folder.clean_cache_folders()
    assert not code['f'].exists()
    assert time.time() - marker.stat().st_mtime < HOUR


def test_files_of_torch_are_recognized(folders):
    """The cleaning finds compiled code by the names of the files.  This test fails if a new version
    of torch uses other names."""
    x = torch.ones(3)
    assert torch.equal(torch.compile(lambda x: torch.sin(x) + 1)(x), torch.sin(x) + 1)
    files = {str(path) for path in folders[0].rglob('*') if path.is_file()}
    assert files and files == set(_cache_folder._compiled_code(folders[0]))
