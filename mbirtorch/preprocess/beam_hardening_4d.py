"""This module corrects beam hardening in the sinogram of a 4D scan of an object with plastic
and metal parts.

It is the 4D form of the plastic and metal correction in ``beam_hardening.py``.  Use it through
:meth:`mbirtorch.MACE4DModel.recon_plastic_metal`, as the 3D correction is used through
:meth:`mbirtorch.TomographyModel.recon_plastic_metal`.
"""

import numpy as np
import torch

from .beam_hardening import (_generate_metal_exponent_list, _estimate_BH_model_params,
                             _correct_plastic_sinogram, _estimate_plastic_scaling,
                             _METAL_SUPPORT_FLOOR)
from .recon_utils import apply_cylindrical_mask, multi_threshold_otsu
from ..utilities import construct_time_frame_models

__all__ = ['segment_plastic_metal_4d', 'correct_sino_plastic_metal_4d']


def segment_plastic_metal_4d(recon_4d, num_metal, radial_margin=None, top_margin=None,
                             bottom_margin=None):
    """
    This function segments every frame of a 4D reconstruction into a plastic mask and one mask
    for each metal.  It is the 4D form of ``segment_plastic_metal``.  It uses one set of Otsu
    thresholds for all frames, so a voxel value gets the same class in every frame.

    Args:
        recon_4d (numpy.ndarray): The reconstruction, with shape (num_frames, num_rows,
            num_cols, num_slices).
        num_metal (int): The number of metals.
        radial_margin, top_margin, bottom_margin (int or None, optional): The margins of the
            cylindrical mask of each frame.  None means the defaults of
            ``segment_plastic_metal``.  Defaults to None.

    Returns:
        tuple: ``(plastic_mask, metal_masks, plastic_scale, metal_scales)``, as in
        ``segment_plastic_metal``.  The masks are boolean arrays with the shape of
        ``recon_4d``.  Each scale is the mean of ``recon_4d`` over its mask in all frames.
    """
    if num_metal <= 0:
        raise ValueError('num_metal must be positive')
    recon_4d = np.asarray(recon_4d, dtype=np.float32)
    num_rows, num_cols, num_slices = recon_4d.shape[1:]
    if radial_margin is None:
        radial_margin = max(2, min(10, min(num_rows, num_cols) // 25))
    if top_margin is None:
        top_margin = max(2, min(10, num_slices // 25))
    if bottom_margin is None:
        bottom_margin = max(2, min(10, num_slices // 25))

    masked = np.stack([apply_cylindrical_mask(volume, radial_margin=radial_margin,
                                              top_margin=top_margin, bottom_margin=bottom_margin)
                       for volume in recon_4d])
    thresholds = [float(t) for t in multi_threshold_otsu(masked, classes=num_metal + 2)]

    # Class k holds the values in (thresholds[k - 1], thresholds[k]].  The last class has no
    # upper limit.  Class 0 is the background, class 1 the plastic, and class k + 2 metal k.
    labels = np.digitize(masked, thresholds, right=True).astype(np.int8)
    del masked
    plastic_mask = labels == 1
    metal_masks = [labels == k + 2 for k in range(num_metal)]

    def mean_over(mask):
        return float(recon_4d[mask].mean()) if mask.any() else 0.0

    return plastic_mask, metal_masks, mean_over(plastic_mask), [mean_over(m) for m in metal_masks]


def correct_sino_plastic_metal_4d(mace_model, measured_sino, recon_4d, num_metal=1, order=3,
                                  alpha=1, beta=0.002, gamma=0.1, num_constraint_update_iter=10,
                                  radial_margin=None, top_margin=None, bottom_margin=None):
    """
    This function corrects beam hardening in the sinogram of a 4D scan of an object with
    plastic and metal parts.  It is the 4D form of ``correct_sino_plastic_metal``.  The function
    corrects each frame on its own.  Each frame uses its own plastic and metal masks and fits its
    own parameters of the beam hardening model to its own views.  The function changes only the
    rays that meet the metal.

    Args:
        mace_model (MACE4DModel): The model of the 4D reconstruction.
        measured_sino (numpy.ndarray): The measured sinogram of the whole scan.
        recon_4d (numpy.ndarray): A 4D reconstruction from ``mace_model``.  The function
            segments it into plastic and metal regions.
        num_metal, order, alpha, beta, gamma, num_constraint_update_iter: The same as in
            ``correct_sino_plastic_metal``.
        radial_margin, top_margin, bottom_margin (int or None, optional): The margins of the
            segmentation mask.  See :func:`segment_plastic_metal_4d`.  Defaults to None.

    Returns:
        list of numpy.ndarray: One corrected sinogram for each frame, with the views of that
        frame.  A view that lies in two frames has one corrected copy in each of them.
    """
    corrected, _ = _correct_sino_plastic_metal_4d_with_info(
        mace_model, measured_sino, recon_4d, num_metal=num_metal, order=order, alpha=alpha,
        beta=beta, gamma=gamma, num_constraint_update_iter=num_constraint_update_iter,
        radial_margin=radial_margin, top_margin=top_margin, bottom_margin=bottom_margin)
    return corrected


def _correct_sino_plastic_metal_4d_with_info(mace_model, measured_sino, recon_4d, num_metal=1,
                                             order=3, alpha=1, beta=0.002, gamma=0.1,
                                             num_constraint_update_iter=10, radial_margin=None,
                                             top_margin=None, bottom_margin=None):
    """This function is :func:`correct_sino_plastic_metal_4d`.  It also returns a dict with the
    segmentation scales under ``'plastic_scale'`` and ``'metal_scales'``, the fitted parameters
    of each frame under ``'theta'``, and the statistics of the fit of each frame under
    ``'stats'``."""
    measured_sino = np.asarray(measured_sino, dtype=np.float32)
    settings = dict(order=order, alpha=alpha, beta=beta, gamma=gamma,
                    num_constraint_update_iter=num_constraint_update_iter,
                    device=mace_model.devices[0])

    # The projections use their own copies of the frame models, so that they do not change the
    # device bindings of the models that MACE4DModel.recon uses.
    model_list, _ = construct_time_frame_models(
        mace_model.ct_model, frames_per_rotation=mace_model.frames_per_rotation,
        frame_overlap_factor=mace_model.frame_overlap_factor)
    model_list = model_list[:mace_model.num_frames]

    plastic_mask, metal_masks, plastic_scale, metal_scales = segment_plastic_metal_4d(
        recon_4d, num_metal, radial_margin=radial_margin, top_margin=top_margin,
        bottom_margin=bottom_margin)
    plastic, metals = _frame_material_sinograms(recon_4d, model_list, plastic_mask, metal_masks,
                                                plastic_scale)
    del plastic_mask, metal_masks

    results = [_fit_and_correct(measured_sino[view_slice], plastic[t], metals[t], **settings)
               for t, view_slice in enumerate(mace_model.view_slices)]
    info = {'plastic_scale': plastic_scale, 'metal_scales': metal_scales,
            'theta': np.stack([theta for _, theta, _ in results]),
            'stats': [stats for _, _, stats in results]}
    return [corrected for corrected, _, _ in results], info


def _frame_material_sinograms(recon_4d, model_list, plastic_mask, metal_masks, plastic_scale):
    """This function forward projects the plastic and metal parts of each frame onto the views
    of that frame.  The plastic part is the plastic mask times the plastic scale.  Each metal
    part is the reconstruction inside that metal mask.  It returns one plastic sinogram and a
    list of metal sinograms for each frame."""
    plastic, metals = [], []
    for t, model in enumerate(model_list):
        volume = np.asarray(recon_4d[t], dtype=np.float32)
        plastic_volume = np.where(plastic_mask[t], np.float32(plastic_scale), np.float32(0))
        plastic.append(np.asarray(model.forward_project(plastic_volume), dtype=np.float32))
        metals.append([np.asarray(model.forward_project(np.where(mask[t], volume, np.float32(0))),
                                  dtype=np.float32)
                       for mask in metal_masks])
    return plastic, metals


def _fit_and_correct(measured, plastic, metals, order, alpha, beta, gamma,
                     num_constraint_update_iter, device):
    """
    This function fits the beam hardening model to one set of sinograms and returns the
    corrected sinogram.  It is the fit and correction of ``correct_sino_plastic_metal`` applied
    to given plastic and metal sinograms, except that every ray that misses the metal keeps its
    measured value.

    Returns:
        (corrected, theta, stats): The corrected sinogram as a float32 numpy array, the fitted
        parameters, and a dict with the fraction of rays that meet the metal and the mean
        change that the 3D correction would make at the rays that miss the metal.
    """
    num_metal = len(metals)
    metal_exponent_list = _generate_metal_exponent_list(num_metal, order)
    cross_exponent_list = _generate_metal_exponent_list(num_metal, order - 1)
    num_metal_terms = len(metal_exponent_list)
    num_cross_terms = len(cross_exponent_list)
    H_exponent_list = ([(1,) + (0,) * num_metal] +
                       [(1, *t) for t in cross_exponent_list] +
                       [(0, *t) for t in metal_exponent_list])

    def to_device(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    measured = to_device(measured)
    plastic = to_device(plastic)
    metals = [to_device(m) for m in metals]

    plastic_scale = float(torch.max(torch.abs(plastic)))
    metal_scales = [float(torch.max(torch.abs(m))) for m in metals]
    if not plastic_scale > 0:
        raise ValueError('The plastic sinogram is empty.  Check the segmentation.')
    for k, scale in enumerate(metal_scales):
        if not scale > 0:
            raise ValueError(f'The sinogram of metal {k} is empty.  Check the segmentation.')
    plastic = plastic / plastic_scale
    metals = [m / s for m, s in zip(metals, metal_scales)]

    theta = _estimate_BH_model_params(plastic, metals, measured, H_exponent_list,
                                      num_cross_terms, alpha, beta, num_constraint_update_iter)
    plastic_corrected = _correct_plastic_sinogram(measured, plastic, metals, theta,
                                                  H_exponent_list, num_cross_terms,
                                                  num_metal_terms, plastic_scale, gamma)
    scale = _estimate_plastic_scaling(plastic, metals, measured, plastic_corrected)
    corrected = scale * plastic_corrected
    for m, s in zip(metals, metal_scales):
        corrected = corrected + s * m

    # A ray meets the metal where some normalized metal sinogram exceeds the floor that the fit
    # uses for its metal constraints.  The 3D correction also sets the negative values of the
    # other rays to zero, which puts a haze in the air of a 4D reconstruction.
    support = torch.zeros_like(measured, dtype=torch.bool)
    for m in metals:
        support = support | (m > _METAL_SUPPORT_FLOOR)
    stats = {'metal_ray_fraction': float(support.float().mean()),
             'nonmetal_mean_change': float((corrected - measured)[~support].mean())
             if bool((~support).any()) else 0.0}
    corrected = torch.where(support, corrected, measured)
    return (corrected.cpu().numpy().astype(np.float32), np.asarray(theta, dtype=np.float64),
            stats)
