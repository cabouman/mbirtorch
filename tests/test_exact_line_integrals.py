"""Exact line integral tests for the cone beam model with a flat and a curved detector.

The object is a long uniform cylinder of density 1 on the rotation axis.  Its line integrals are
computed from a formula, so they do not depend on the projector under test.  One test compares
the forward projection with these values.  The other test reconstructs the exact values with
recon_fdk and compares the result with 1.
"""

import numpy as np
import pytest

import mbirtorch

SOURCE_ISO_DIST = 100.0
SOURCE_DETECTOR_DIST = 200.0
DELTA_VOXEL = 1.0
DELTA_DET = 2.0
SINOGRAM_SHAPE = (180, 40, 112)
# The largest allowed relative error of the forward projection, and of the FDK values.
FORWARD_TOLERANCE = 0.005
FDK_TOLERANCE = 0.005
# The rays used in the forward test pass at least this far inside the edge of the cylinder.
EDGE_MARGIN = 6.0
# The largest allowed relative difference between the forward projection error in the outer rows
# and in the middle rows of the same channels.
ROW_TOLERANCE = 0.0005
# The detector for the row test has this many rows, so that its rays have large elevation angles.
TALL_NUM_ROWS = 96
# The row test uses the rays whose channel coordinate is at least this far from the center.
OUTER_CHANNEL_DISTANCE = 55.0


def make_model(use_curved_detector, any_device, sinogram_shape=SINOGRAM_SHAPE):
    angles = np.linspace(0, 2 * np.pi, sinogram_shape[0], endpoint=False).astype(np.float32)
    model = mbirtorch.ConeBeamModel(sinogram_shape, angles,
                                    source_detector_dist=SOURCE_DETECTOR_DIST,
                                    source_iso_dist=SOURCE_ISO_DIST,
                                    use_curved_detector=use_curved_detector)
    model.configure_devices(devices=[any_device])
    model.set_params(no_warning=True, verbose=0, delta_voxel=DELTA_VOXEL,
                     delta_det_channel=DELTA_DET, delta_det_row=DELTA_DET)
    return model


def cylinder_view(radius, use_curved_detector, sinogram_shape=SINOGRAM_SHAPE):
    """Return the exact line integrals of the cylinder for one view, and the distance of each
    ray from the rotation axis.  Both arrays have shape (rows, channels)."""
    _, num_rows, num_channels = sinogram_shape
    u = (np.arange(num_channels) - (num_channels - 1) / 2) * DELTA_DET
    v = (np.arange(num_rows) - (num_rows - 1) / 2) * DELTA_DET
    v_grid, u_grid = np.meshgrid(v, u, indexing='ij')
    sdd = SOURCE_DETECTOR_DIST
    if use_curved_detector:
        # u is arc length, and v is the height on the cylinder of radius sdd around the source.
        distance = SOURCE_ISO_DIST * np.abs(np.sin(u_grid / sdd))
        length_ratio = np.sqrt(sdd ** 2 + v_grid ** 2) / sdd
    else:
        distance = SOURCE_ISO_DIST * np.abs(u_grid) / np.sqrt(sdd ** 2 + u_grid ** 2)
        length_ratio = np.sqrt(sdd ** 2 + u_grid ** 2 + v_grid ** 2) / np.sqrt(sdd ** 2 + u_grid ** 2)
    chord = 2 * np.sqrt(np.maximum(radius ** 2 - distance ** 2, 0))
    return chord * length_ratio, distance


@pytest.mark.parametrize('use_curved_detector', [False, True])
def test_forward_projection_matches_exact_line_integrals(use_curved_detector, any_device):
    model = make_model(use_curved_detector, any_device)
    num_rows, num_cols, num_slices = (int(n) for n in model.get_params('recon_shape'))
    radius = 40.0
    y = (np.arange(num_rows) - (num_rows - 1) / 2) * DELTA_VOXEL
    x = (np.arange(num_cols) - (num_cols - 1) / 2) * DELTA_VOXEL
    disk = (x[None, :] ** 2 + y[:, None] ** 2 <= radius ** 2).astype(np.float32)
    image = np.repeat(disk[:, :, None], num_slices, axis=2)

    # The cylinder is the same in every view.  The average over the views removes the effect
    # of the stepped edge of the cylinder on the voxel grid.
    projection = np.asarray(model.forward_project(image)).mean(axis=0)
    exact, distance = cylinder_view(radius, use_curved_detector)
    # The top and bottom rows see rays that leave the volume through its top or bottom.
    middle_rows = slice(num_slices // 4, -(num_slices // 4))
    inside = distance[middle_rows] <= radius - EDGE_MARGIN
    ratio = projection[middle_rows][inside] / exact[middle_rows][inside]
    print(f'curved={use_curved_detector}: forward / exact from {ratio.min():.4f} '
          f'to {ratio.max():.4f}')
    assert np.max(np.abs(ratio - 1)) < FORWARD_TOLERANCE


@pytest.mark.parametrize('use_curved_detector', [False, True])
def test_forward_projection_error_is_the_same_in_every_row(use_curved_detector, any_device):
    """The elevation angle of a ray depends on its row and on its channel.  This test compares
    the outer rows with the middle rows of the same channels, far from the center channel."""
    sinogram_shape = (SINOGRAM_SHAPE[0], TALL_NUM_ROWS, SINOGRAM_SHAPE[2])
    model = make_model(use_curved_detector, any_device, sinogram_shape)
    num_rows, num_cols, num_slices = (int(n) for n in model.get_params('recon_shape'))
    radius = 40.0
    y = (np.arange(num_rows) - (num_rows - 1) / 2) * DELTA_VOXEL
    x = (np.arange(num_cols) - (num_cols - 1) / 2) * DELTA_VOXEL
    disk = (x[None, :] ** 2 + y[:, None] ** 2 <= radius ** 2).astype(np.float32)
    image = np.repeat(disk[:, :, None], num_slices, axis=2)

    projection = np.asarray(model.forward_project(image)).mean(axis=0)
    exact, distance = cylinder_view(radius, use_curved_detector, sinogram_shape)
    u = (np.arange(sinogram_shape[2]) - (sinogram_shape[2] - 1) / 2) * DELTA_DET
    channels = (np.abs(u) >= OUTER_CHANNEL_DISTANCE) & (distance[0] <= radius - EDGE_MARGIN)
    assert channels.sum() >= 4
    ratio = projection[:, channels] / exact[:, channels]
    # The rows of the outer quarters see rays that leave the volume through its top or bottom.
    quarter = TALL_NUM_ROWS // 4
    middle = ratio[TALL_NUM_ROWS // 2 - 2:TALL_NUM_ROWS // 2 + 2].mean()
    outer = np.concatenate([ratio[quarter:quarter + 4], ratio[-quarter - 4:-quarter]]).mean()
    print(f'curved={use_curved_detector}: outer rows / middle rows = {outer / middle:.5f}')
    assert abs(outer / middle - 1) < ROW_TOLERANCE


@pytest.mark.parametrize('use_curved_detector', [False, True])
def test_recon_fdk_of_exact_line_integrals(use_curved_detector, any_device):
    model = make_model(use_curved_detector, any_device)
    radius = 45.0
    view, _ = cylinder_view(radius, use_curved_detector)
    sinogram = np.broadcast_to(view, SINOGRAM_SHAPE).astype(np.float32).copy()

    recon = np.asarray(model.recon_fdk(sinogram))
    num_rows, num_cols, num_slices = recon.shape
    row, col, mid = num_rows // 2, num_cols // 2, num_slices // 2
    # Each entry is (column offset, slice offset) from the center of the volume.
    for col_offset, slice_offset in [(0, 0), (20, 0), (35, 0), (0, 8), (0, 16), (30, 12)]:
        value = recon[row - 1:row + 1, col + col_offset - 1:col + col_offset + 1,
                      mid + slice_offset - 1:mid + slice_offset + 1].mean()
        print(f'curved={use_curved_detector}: offset ({col_offset}, {slice_offset}) '
              f'value {value:.4f}')
        assert abs(value - 1) < FDK_TOLERANCE
