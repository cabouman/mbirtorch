import re
from pathlib import Path
import numpy as np
import mbirtorch
import mbirtorch.preprocess as mtp
from . import _loader_utils as lu

# These are the names of the scanner files that the loader reads from the scan folder.
_LOG_NAME = '0_reco_dll.log'
_SCAN_NAME = 'UncorrectedSingle.uint16'
# The mean of an open beam frame must be at least this many times the mean of a dark frame.
_MIN_BLANK_TO_DARK_RATIO = 2.0

_NUMBER = r'([-+]?[\d.]+(?:[eE][-+]?\d+)?)'


def get_sino_and_model(scan_dir, *, downsample_factor=(1, 1), subsample_view_factor=1, crop_pixels_sides=0,
                       crop_pixels_top=0, crop_pixels_bottom=0, auto_crop=False, verbose=1,
                       background_offset='per_view', batch_size=90):
    """
    This function loads a Zeiss Metrotom scan, computes its sinogram, and returns a cone beam
    model for the scan.  It reads the geometry from the scanner log, and it removes the sideways
    shift that the scanner gives the object at each view.  The model measures all lengths in mm.

    Args:
        scan_dir (str): The path to the Metrotom scan folder, which contains
            ``0_reco_dll.log`` and ``UncorrectedSingle.uint16``.
        downsample_factor (tuple[int, int], optional): The downsampling factors along the
            detector rows and channels.  The downsampling averages blocks of pixels.  Defaults
            to (1, 1).
        subsample_view_factor (int, optional): The function keeps every n-th view.  Defaults
            to 1.
        crop_pixels_sides (int, optional): The number of pixels to crop from each side of the
            detector.  Defaults to 0.
        crop_pixels_top (int, optional): The number of pixels to crop from the top of the
            detector.  Defaults to 0.
        crop_pixels_bottom (int, optional): The number of pixels to crop from the bottom of the
            detector.  Defaults to 0.
        auto_crop (bool, optional): If True, the function removes the blank margins of the
            sinogram and shrinks the reconstruction to match.  Defaults to False.
        verbose (int, optional): The value 0 prints nothing, and 1 prints progress.  Defaults
            to 1.
        background_offset (str, optional): The background offset correction, which is
            'per_view', 'global', or None.  Defaults to 'per_view'.
        batch_size (int, optional): The number of views per batch when the function computes
            the sinogram.  Defaults to 90.

    Returns:
        tuple: ``(sino, model)``.  The sinogram ``sino`` has shape (num_views, num_det_rows,
        num_det_channels).  The ``model`` is a ConeBeamModel with its parameters set.

    Example:
        .. code-block:: python

            sino, model = mbirtorch.preprocess.metrotom.get_sino_and_model(scan_dir)
            recon, recon_dict = model.recon(sino)
    """
    sino, required_params, optional_params = _compute_sino_and_params(
        scan_dir, downsample_factor=downsample_factor, subsample_view_factor=subsample_view_factor,
        crop_pixels_sides=crop_pixels_sides, crop_pixels_top=crop_pixels_top, crop_pixels_bottom=crop_pixels_bottom,
        verbose=verbose, background_offset=background_offset, batch_size=batch_size)
    return lu.finalize_model(sino, required_params, optional_params, auto_crop=auto_crop)


def _compute_sino_and_params(scan_dir, downsample_factor=(1, 1), subsample_view_factor=1, crop_pixels_sides=0,
                             crop_pixels_top=0, crop_pixels_bottom=0, verbose=1, background_offset='per_view',
                             batch_size=90):
    """
    This function loads a Metrotom scan, and it computes the sinogram and the model parameters
    for :func:`get_sino_and_model`.  The docstring of :func:`get_sino_and_model` describes the
    arguments.

    Returns:
        tuple: ``(sino, required_params, optional_params)``.  ``required_params`` holds the
        ConeBeamModel constructor arguments and ``geometry_type``.  ``optional_params`` holds
        the ``set_params`` arguments.
    """
    if verbose > 0:
        print('\n########## Loading Metrotom scans and geometry')
    obj_scan, blank_scan, dark_scan, metrotom_params = load_scans_and_params(
        scan_dir, subsample_view_factor=subsample_view_factor, verbose=verbose)
    cone_beam_params, optional_params, view_params = convert_metrotom_to_mbirtorch_params(
        metrotom_params, downsample_factor=downsample_factor, crop_pixels_sides=crop_pixels_sides,
        crop_pixels_top=crop_pixels_top, crop_pixels_bottom=crop_pixels_bottom)

    obj_scan, blank_scan, dark_scan, _ = mtp.crop_view_data(
        obj_scan, blank_scan, dark_scan, crop_pixels_sides=crop_pixels_sides, crop_pixels_top=crop_pixels_top,
        crop_pixels_bottom=crop_pixels_bottom)
    if verbose > 0:
        print('\n########## Computing sinogram')
    sino = mtp.scan_to_sino(obj_scan, blank_scan, dark_scan, (), downsample_factor=downsample_factor,
                            batch_size=batch_size)
    del obj_scan, blank_scan, dark_scan

    if verbose > 0:
        print('\n########## Removing the object shift of each view')
    sino = mtp.correct_det_alignment(mbirtorch.build_model(cone_beam_params, optional_params), sino, view_params)
    if background_offset not in (None, 'none'):
        if verbose > 0:
            print(f'\n########## Correcting background offset ({background_offset})')
        sino = mtp.correct_background_offset(sino, option=background_offset)
    if verbose > 0:
        print(f'sinogram shape = {sino.shape}, min {sino.min():.4f}, max {sino.max():.4f}')
    return sino, cone_beam_params, optional_params


def read_metrotom_log(scan_dir):
    """
    This function reads the geometry of a Metrotom scan from the scanner log
    ``0_reco_dll.log``.

    Args:
        scan_dir (str or pathlib.Path): The path to the Metrotom scan folder.

    Returns:
        dict: The detector size (``num_det_rows``, ``num_det_channels``) and pitch
        (``delta_det_row``, ``delta_det_channel``, in mm), ``source_iso_dist`` and
        ``source_detector_dist`` (mm), ``source_det_row`` and ``source_det_channel`` (the
        location of the source on the detector, in pixels), ``num_views``, ``angles_deg``, and
        ``obj_shift`` (the x, y, and z object shift of each view in mm, with shape
        (num_views, 3)).

    Raises:
        FileNotFoundError: If ``scan_dir`` does not contain ``0_reco_dll.log``.
        ValueError: If an entry is missing from the log.
    """
    log_file = Path(scan_dir).expanduser() / _LOG_NAME
    if not log_file.is_file():
        raise FileNotFoundError(f'{log_file} does not exist; scan_dir must be the Metrotom scan folder.')
    with open(log_file, errors='replace') as f:
        text = f.read()

    def find(pattern, what):
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f'{log_file} has no entry for the {what}.')
        return [float(g) for g in match.groups()]

    num_det_channels, num_det_rows = find(r'size:\s*(\d+)x(\d+)\s*pixels', 'detector size')
    delta_det_channel, delta_det_row = find(rf'pitch:\s*\({_NUMBER} mm,\s*{_NUMBER} mm\)', 'detector pitch')
    source_det_channel, source_det_row = find(rf'source location on detector:\s*\({_NUMBER},\s*{_NUMBER}\)',
                                               'source location on the detector')
    source_iso_dist, = find(rf'distance source - rotation axis:\s*{_NUMBER} mm', 'source to axis distance')
    source_detector_dist, = find(rf'distance source - detector:\s*{_NUMBER} mm', 'source to detector distance')
    num_views = int(find(r'number of projections:\s*(\d+)', 'number of projections')[0])

    # The table has one line per view: index, angle, weight, the source shift (x, y, z), and the
    # object shift (x, y, z).
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith('index')), None)
    if header is None or len(lines) < header + 1 + num_views:
        raise ValueError(f'{log_file} has no table of the {num_views} views.')
    table = np.array([line.split() for line in lines[header + 1:header + 1 + num_views]], dtype=np.float64)
    return dict(num_det_rows=int(num_det_rows), num_det_channels=int(num_det_channels),
                delta_det_row=delta_det_row, delta_det_channel=delta_det_channel,
                source_iso_dist=source_iso_dist, source_detector_dist=source_detector_dist,
                source_det_row=source_det_row, source_det_channel=source_det_channel,
                num_views=num_views, angles_deg=table[:, 1], obj_shift=table[:, 6:9])


def load_scans_and_params(scan_dir, subsample_view_factor=1, verbose=1):
    """
    This function loads the object, blank, and dark scans and the geometry of a Metrotom scan.
    The file ``UncorrectedSingle.uint16`` holds the dark frames and the open beam frames before
    the views.  The function separates the dark frames from the open beam frames by their mean
    values.

    Args:
        scan_dir (str or pathlib.Path): The path to the Metrotom scan folder.
        subsample_view_factor (int, optional): The function keeps every n-th view.  Defaults
            to 1.
        verbose (int, optional): The verbosity level.  Defaults to 1.

    Returns:
        tuple: ``(obj_scan, blank_scan, dark_scan, metrotom_params)``.  The three scans have
        shape (num_frames, num_det_rows, num_det_channels).  ``obj_scan`` is read from the file
        only when it is used.  ``metrotom_params`` is the dict from :func:`read_metrotom_log`
        for the views that are kept.

    Raises:
        FileNotFoundError: If ``scan_dir`` does not contain the log or the scan file.
        ValueError: If the size of the scan file does not match the log, or if the dark frames
            cannot be separated from the open beam frames.
    """
    scan_dir = Path(scan_dir).expanduser()
    params = read_metrotom_log(scan_dir)
    scan_file = scan_dir / _SCAN_NAME
    if not scan_file.is_file():
        raise FileNotFoundError(f'{scan_file} does not exist.')
    num_rows, num_channels, num_views = params['num_det_rows'], params['num_det_channels'], params['num_views']
    frames = np.memmap(scan_file, dtype='<u2', mode='r')
    num_reference = frames.size // (num_rows * num_channels) - num_views
    if frames.size % (num_rows * num_channels) != 0 or num_reference < 2:
        raise ValueError(f'{scan_file} holds {frames.size} values, which does not match {num_views} views of '
                         f'{num_rows} x {num_channels} pixels plus dark and open beam frames.')
    frames = frames.reshape(-1, num_rows, num_channels)

    reference = np.array(frames[:num_reference])
    means = reference.mean(axis=(1, 2))
    if means.max() < _MIN_BLANK_TO_DARK_RATIO * means.min():
        raise ValueError(f'The dark frames cannot be separated from the open beam frames in {scan_file}; the frame '
                         f'means range from {means.min():.1f} to {means.max():.1f}.')
    is_dark = means < (means.min() + means.max()) / 2.0
    dark_scan, blank_scan = reference[is_dark], reference[~is_dark]
    obj_scan = frames[num_reference::subsample_view_factor]

    params['angles_deg'] = params['angles_deg'][::subsample_view_factor]
    params['obj_shift'] = params['obj_shift'][::subsample_view_factor]
    if verbose > 0:
        print(f'Metrotom scan {scan_dir}')
        print(f'   {len(obj_scan)} of {num_views} views, {len(dark_scan)} dark frames, {len(blank_scan)} open beam '
              f'frames')
        print(f'   detector {num_rows} rows x {num_channels} channels, pitch {params["delta_det_row"]} x '
              f'{params["delta_det_channel"]} mm')
        print(f'   source to axis {params["source_iso_dist"]} mm, source to detector '
              f'{params["source_detector_dist"]} mm')
    return obj_scan, blank_scan, dark_scan, params


def convert_metrotom_to_mbirtorch_params(metrotom_params, downsample_factor=(1, 1), crop_pixels_sides=0,
                                         crop_pixels_top=0, crop_pixels_bottom=0):
    """
    This function converts the Metrotom geometry into mbirtorch parameters.  The parameters
    account for the crop and the downsampling.

    Args:
        metrotom_params (dict): The geometry from :func:`read_metrotom_log`.
        downsample_factor (tuple[int, int], optional): The downsampling factors along the
            detector rows and channels.  Defaults to (1, 1).
        crop_pixels_sides (int, optional): The number of pixels cropped from each side of the
            detector.  Defaults to 0.
        crop_pixels_top (int, optional): The number of pixels cropped from the top of the
            detector.  Defaults to 0.
        crop_pixels_bottom (int, optional): The number of pixels cropped from the bottom of the
            detector.  Defaults to 0.

    Returns:
        tuple: ``(cone_beam_params, optional_params, view_params)``.  ``cone_beam_params`` holds
        the ConeBeamModel constructor arguments and ``geometry_type``.  ``optional_params``
        holds the ``set_params`` arguments.  ``view_params`` holds the correction of each view
        for :func:`mbirtorch.preprocess.correct_det_alignment`, which removes the object shift.
    """
    p = metrotom_params
    num_det_rows, num_det_channels = p['num_det_rows'], p['num_det_channels']
    delta_det_row, delta_det_channel = p['delta_det_row'], p['delta_det_channel']
    source_iso_dist, source_detector_dist = p['source_iso_dist'], p['source_detector_dist']
    magnification = source_detector_dist / source_iso_dist

    # The offsets are the location of the source on the detector relative to the detector center.
    # The detector center is taken at half the number of pixels, as in the ORNL reconstruction scripts.
    det_row_offset = (p['source_det_row'] - num_det_rows / 2.0) * delta_det_row
    det_channel_offset = (p['source_det_channel'] - num_det_channels / 2.0) * delta_det_channel
    num_det_rows, num_det_channels, det_row_offset, det_channel_offset = lu.apply_config_crop(
        num_det_rows, num_det_channels, det_row_offset, det_channel_offset, delta_det_row, delta_det_channel,
        crop_pixels_top=crop_pixels_top, crop_pixels_bottom=crop_pixels_bottom, crop_pixels_sides=crop_pixels_sides)
    # Averaging blocks of pixels drops the leftover rows and channels at the bottom and right.
    # Dropping these pixels moves the detector center by half of the dropped pixels.
    det_row_offset += (num_det_rows % downsample_factor[0]) / 2.0 * delta_det_row
    det_channel_offset += (num_det_channels % downsample_factor[1]) / 2.0 * delta_det_channel
    num_det_rows //= downsample_factor[0]
    num_det_channels //= downsample_factor[1]
    delta_det_row *= downsample_factor[0]
    delta_det_channel *= downsample_factor[1]

    angles = np.ascontiguousarray(np.deg2rad(p['angles_deg']), dtype=np.float32)
    cone_beam_params = dict(sinogram_shape=(len(angles), int(num_det_rows), int(num_det_channels)), angles=angles,
                            source_detector_dist=float(source_detector_dist), source_iso_dist=float(source_iso_dist),
                            geometry_type=str(mbirtorch.ConeBeamModel))
    optional_params = dict(delta_det_channel=float(delta_det_channel), delta_det_row=float(delta_det_row),
                           delta_voxel=float(delta_det_channel / magnification),
                           det_channel_offset=float(det_channel_offset), det_row_offset=float(det_row_offset),
                           recon_slice_offset=float(-det_row_offset / magnification), alu_unit='mm', alu_value=1.0)
    # An object shift moves the view on the detector by the shift times the magnification.  The x
    # shift moves the view along the rows and the y shift along the channels, as in the ORNL
    # reconstruction scripts.
    view_params = dict(det_row_offset=-magnification * p['obj_shift'][:, 0],
                       det_channel_offset=-magnification * p['obj_shift'][:, 1])
    return cone_beam_params, optional_params, view_params
