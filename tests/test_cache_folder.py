"""These tests check the choice of the folders for compiled code and the limit on their size.  Torch
can compile only in a folder that supports file locks."""

import errno
import os
import pathlib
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


@pytest.mark.parametrize('variable, name', [('TORCHINDUCTOR_CACHE_DIR', 'torch_cache'),
                                            ('TRITON_CACHE_DIR', 'triton_cache')])
@pytest.mark.parametrize('num_unusable', [0, 1, 2, 3])
def test_first_usable_folder_is_chosen(folders, num_unusable, variable, name, capsys):
    folders = [pathlib.Path(os.environ[variable]),
               *(path.with_name(path.name.replace('torch_cache', name)) for path in folders[1:])]
    for folder in folders[:num_unusable]:
        folder.parent.mkdir(exist_ok=True)
        folder.write_text('A file at this path prevents the use of the folder.')
    assert _cache_folder._choose_folder(variable, name) is None
    chosen = str(folders[num_unusable])
    assert os.environ[variable] == chosen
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
    _cache_folder.prepare_cache_folders.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for fn in (lambda x: x + 1, lambda x: 2 * x):
            x = torch.ones(3)
            assert torch.equal(projectors.maybe_compile(fn, enabled=True)(x), fn(x))
    _cache_folder.prepare_cache_folders.cache_clear()
    assert len(caught) == 1
    assert all(str(folder) in str(caught[0].message) for folder in folders)
    # Triton works without file locks, so its folder does not change.
    assert os.environ['TRITON_CACHE_DIR'] == str(folders[0].with_name('triton'))


def make_file(path, age, num_bytes=1000):
    """This function writes a file that was written ``age`` seconds ago.  The file was last read
    now, because the cleaning must not use the time of the last read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(num_bytes))
    os.utime(path, (time.time(), time.time() - age))
    return path


def test_code_is_kept_below_the_size_limit(folders):
    old_code = make_file(folders[0] / 'aa' / f'{TORCH_HASH}.py', 400 * DAY)
    _cache_folder.clean_cache_folders()
    assert old_code.exists()


def test_oldest_code_is_deleted_above_the_size_limit(folders, monkeypatch):
    monkeypatch.setattr(_cache_folder, 'MAX_FOLDER_BYTES', 2500)
    torch_folder, triton_folder = folders[0], folders[0].parent / 'triton'
    ages = {'b': HOUR, 'c': 47 * HOUR, 'd': 3 * DAY, 'e': 4 * DAY, 'f': 31 * DAY}
    code = {c: make_file(torch_folder / 'aa' / f'{c}{TORCH_HASH[1:]}.py', age)
            for c, age in ages.items()}
    entry = make_file(torch_folder / 'fxgraph/aa' / TORCH_HASH / TORCH_HASH, 31 * DAY)
    # On macOS, the compiler writes a folder like this one for each compiled library.
    symbols = torch_folder / 'aa' / f'{TORCH_HASH}.so.dSYM'
    make_file(symbols / 'Contents/Info.plist', 31 * DAY)
    make_file(symbols / 'Contents/Resources/DWARF' / f'{TORCH_HASH}.so', 31 * DAY)
    # On a GPU, torch writes a file like this one for each tuning.
    tuning = make_file(torch_folder / 'aa' / f'{"0" * 64}.best_config', 31 * DAY)
    other_files = [make_file(torch_folder / name, 31 * DAY)
                   for name in ('notes.txt', 'aa/notes.txt', f'data/{TORCH_HASH}.py')]
    # Triton needs all files of a kernel, so the newest file counts for the whole kernel.
    old_kernel, new_kernel = triton_folder / TRITON_HASH, triton_folder / ('B' + TRITON_HASH[1:])
    for kernel, age in ((old_kernel, 31 * DAY), (new_kernel, HOUR)):
        make_file(kernel / 'kernel.cubin', 31 * DAY)
        make_file(kernel / 'kernel.json', age)

    _cache_folder.clean_cache_folders()
    # The oldest code is deleted first.  The files b, c, and d hold more than the limit, but b and
    # c were written in the last 48 hours.
    assert {c for c, path in code.items() if path.exists()} == {'b', 'c'}
    assert not entry.parent.exists()
    assert not symbols.exists() and not tuning.exists()
    assert all(path.exists() for path in other_files)
    assert not old_kernel.exists() and len(list(new_kernel.iterdir())) == 2

    # The next cleaning happens after a day.
    make_file(code['f'], 31 * DAY)
    _cache_folder.clean_cache_folders()
    assert code['f'].exists()
    marker = torch_folder / _cache_folder.CLEANING_MARKER
    os.utime(marker, (time.time() - 25 * HOUR,) * 2)
    _cache_folder.clean_cache_folders()
    assert not code['f'].exists()
    assert time.time() - marker.stat().st_mtime < HOUR


@pytest.mark.parametrize('compile_device', ['cpu'] + ['cuda'] * torch.cuda.is_available())
def test_files_of_the_compilers_are_recognized(folders, compile_device):
    """The cleaning finds compiled code by the names of the files.  This test fails if a new version
    of torch or Triton uses other names."""
    def fn(x):
        return torch.sin(x).sum(dim=1) + 1

    x = torch.ones(64, 1024, device=compile_device)
    assert torch.allclose(torch.compile(fn)(x), fn(x))
    assert any(path.is_file() for path in folders[0].rglob('*'))
    for folder in (folders[0], folders[0].parent / 'triton'):
        files = {path for path in folder.rglob('*') if path.is_file()}
        recognized = set()
        for item in map(pathlib.Path, _cache_folder._compiled_code(folder) if files else []):
            recognized.update(item.rglob('*') if item.is_dir() else [item])
        assert files == {path for path in recognized if path.is_file()}
