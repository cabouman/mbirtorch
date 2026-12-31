"""This module chooses the folder in which torch stores compiled code, and it deletes old compiled
code.  :func:`prepare_cache_folder` does both."""

import atexit
import contextlib
import functools
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
import warnings

try:
    import fcntl
except ImportError:  # Windows does not have this module.
    fcntl = None

_HOUR = 3600
# The code is checked at most once in this many seconds.
CLEANING_INTERVAL = 24 * _HOUR
# Code that was used in the last MIN_AGE seconds is kept, because a running program may need it.
MIN_AGE = 48 * _HOUR
# Code that was not used in the last MAX_AGE seconds is deleted.
MAX_AGE = 30 * 24 * _HOUR
# If a folder holds more bytes than this, the code that was unused for the longest time is deleted.
MAX_FOLDER_BYTES = 2 ** 30
# The modification time of this file is the time of the last cleaning.
CLEANING_MARKER = '.mbirtorch_last_cleaning'

# The names of compiled code contain a long hash.
_TORCH_HASH = re.compile('[a-z2-7]{51}')
_TRITON_HASH = re.compile('[A-Z2-7]{52}')
# Torch stores compiled code in subfolders with these names.
_TORCH_SUBFOLDER = re.compile('[a-z2-7]{2}|fxgraph|aotautograd|locks')


@functools.cache  # The function acts only once per process.
def prepare_cache_folder():
    """This function prepares the folder for compiled code.  Call it before torch compiles.

    The function sets ``TORCHINDUCTOR_CACHE_DIR`` to a folder that supports file locks.  When the
    program ends, old compiled code is deleted.
    """
    _choose_torch_folder()
    # The code that this program uses is recent when the program ends, so it is not deleted.
    atexit.register(clean_cache_folders)


def _choose_torch_folder():
    """This function sets ``TORCHINDUCTOR_CACHE_DIR`` to the first folder in which file locks work.
    Torch can compile only in such a folder."""
    current = os.environ.get('TORCHINDUCTOR_CACHE_DIR')
    folders = [current] if current else []
    folders.append(os.path.expanduser('~/.mbirtorch/torch_cache'))
    if os.environ.get('SCRATCH'):
        folders.append(os.path.join(os.environ['SCRATCH'], '.mbirtorch', 'torch_cache'))
    # All users share the temporary folder, so the name contains the user.
    user = os.getuid() if hasattr(os, 'getuid') else ''
    shared = os.path.join(tempfile.gettempdir(), f'mbirtorch_torch_cache_{user}')
    folders.append(shared)

    first_error = None
    for folder in folders:
        try:
            _check_locks(folder, must_own=folder == shared)
        except OSError as error:
            first_error = first_error or error
            continue
        if folder != current:
            os.environ['TORCHINDUCTOR_CACHE_DIR'] = folder
        if first_error is not None:
            print(f'mbirtorch cannot create and lock files in {folders[0]} ({first_error}), so it '
                  f'stores compiled code in {folder}.', file=sys.stderr)
        return
    warnings.warn(
        'torch cannot compile, because it cannot create and lock files in '
        f'{", ".join(dict.fromkeys(folders))} ({first_error}).  mbirtorch runs torch functions '
        'without compilation, which is slower.\n'
        'To correct this, choose a folder that supports file locks.  There are two ways to set it, '
        'and you may use either one.\n'
        'In bash, before you start Python:\n'
        '    export TORCHINDUCTOR_CACHE_DIR=/path/to/folder\n'
        'In Python, before you import mbirtorch:\n'
        '    import os\n'
        '    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/folder"', RuntimeWarning,
        stacklevel=2)


def _check_locks(folder, must_own=False):
    """This function raises OSError if a program cannot create and lock files in ``folder``.  With
    ``must_own``, it also raises OSError if the folder belongs to another user, because that user
    could change the compiled code."""
    os.makedirs(folder, mode=0o700 if must_own else 0o777, exist_ok=True)
    if must_own and hasattr(os, 'getuid') and os.stat(folder).st_uid != os.getuid():
        raise PermissionError('The folder belongs to another user')
    with tempfile.TemporaryFile(dir=folder) as file:
        if fcntl is not None:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def clean_cache_folders():
    """This function deletes old compiled code of torch and Triton.  It does nothing in a folder
    that was cleaned less than ``CLEANING_INTERVAL`` seconds ago."""
    now = time.time()
    for name in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR'):
        folder = os.environ.get(name)
        if not folder or not os.path.isdir(folder):
            continue
        marker = os.path.join(folder, CLEANING_MARKER)
        with contextlib.suppress(OSError):
            if os.path.exists(marker) and now - os.path.getmtime(marker) < CLEANING_INTERVAL:
                continue
            pathlib.Path(marker).touch()
            _clean_folder(folder, now)


def _clean_folder(folder, now):
    """This function applies ``MIN_AGE``, ``MAX_AGE``, and ``MAX_FOLDER_BYTES`` to one folder."""
    total_bytes, candidates = 0, []
    for path in _compiled_code(folder):
        with contextlib.suppress(OSError):  # Another program may have deleted the code.
            num_bytes, last_use = _size_and_last_use(path)
            if now - last_use > MAX_AGE:
                _delete(path)
                continue
            total_bytes += num_bytes
            if now - last_use > MIN_AGE:
                candidates.append((last_use, num_bytes, path))
    for _, num_bytes, path in sorted(candidates):
        if total_bytes <= MAX_FOLDER_BYTES:
            break
        # Another program may delete the same code now, so its bytes count as deleted in any case.
        with contextlib.suppress(OSError):
            _delete(path)
        total_bytes -= num_bytes


def _compiled_code(folder):
    """This function yields the path of each file that torch compiled and of each kernel folder of
    Triton.  The function skips all other files, because the user may have chosen a folder that also
    holds other files."""
    with os.scandir(folder) as entries:
        subfolders = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
    for name in subfolders:
        path = os.path.join(folder, name)
        if _TRITON_HASH.match(name):
            yield path  # A kernel folder of Triton.
        elif _TORCH_SUBFOLDER.fullmatch(name):
            for parent, _, files in os.walk(path):
                for file in files:
                    if _TORCH_HASH.search(file):
                        yield os.path.join(parent, file)


def _size_and_last_use(path):
    """This function returns the bytes in a file or kernel folder and the time of its last use.  The
    time of the last change counts too, because some computers do not record when a file is read."""
    files = [os.path.join(parent, name) for parent, _, names in os.walk(path) for name in names]
    stats = [os.stat(file) for file in files or [path]]
    return sum(s.st_size for s in stats), max(max(s.st_atime, s.st_mtime) for s in stats)


def _delete(path):
    """This function deletes one item of compiled code."""
    if os.path.isdir(path):
        # Triton must not find a folder with only some of its files, so the folder is renamed first.
        renamed = path + '.deleted'
        os.rename(path, renamed)
        shutil.rmtree(renamed, ignore_errors=True)
    else:
        os.remove(path)
        parent = os.path.dirname(path)
        if _TORCH_HASH.search(os.path.basename(parent)):  # The folder belongs to this code alone.
            with contextlib.suppress(OSError):  # The folder may still hold other files.
                os.rmdir(parent)
