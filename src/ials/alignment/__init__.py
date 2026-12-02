"""FFHQ-style face alignment (SFD detection, 2D FAN landmarks, FFHQ crop).

This is the alignment every image of the paper went through: the code of FFHQFaceAlignment
(https://github.com/chi0tzp/FFHQFaceAlignment) with its default (reflect) padding, which in
turn takes the SFD detector and the FAN landmark network from face-alignment
(https://github.com/1adrianb/face-alignment, BSD-3-Clause) and the crop from the FFHQ dataset
(https://github.com/NVlabs/ffhq-dataset). ``scripts/dataset/align_ffhq.py`` runs it on a directory.
"""

from .ffhq import align_crop_image, read_image_opencv
from .landmarks import LandmarksEstimation

__all__ = ["LandmarksEstimation", "align_crop_image", "read_image_opencv"]
