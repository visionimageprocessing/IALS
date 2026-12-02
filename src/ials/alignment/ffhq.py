"""FFHQ-style alignment: an oriented square crop around the eyes and mouth.

The crop of the FFHQ dataset (https://github.com/NVlabs/ffhq-dataset), computed from 68
landmarks, with the image extended by reflection and blurred where the crop leaves it.
Taken from FFHQFaceAlignment (https://github.com/chi0tzp/FFHQFaceAlignment).
"""

import cv2
import numpy as np
import PIL.Image
import scipy.ndimage
from PIL import Image


def align_crop_image(image, landmarks, transform_size=256):
    """image: [H, W, 3] uint8 RGB; landmarks: [68, 2]. Returns [S, S, 3] uint8 RGB."""
    lm = landmarks
    lm_eye_left = lm[36: 42]       # left-clockwise
    lm_eye_right = lm[42: 48]      # left-clockwise
    lm_mouth_outer = lm[48: 60]    # left-clockwise

    # Calculate auxiliary vectors
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_left = lm_mouth_outer[0]
    mouth_right = lm_mouth_outer[6]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # Choose oriented crop rectangle
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    # Guard against degenerate / zero-length vector which produces NaNs when normalized
    norm_x = np.hypot(*x)
    if not np.isfinite(norm_x) or norm_x < 1e-8:
        # If eye_to_eye has a valid length, use it as fallback
        if np.hypot(*eye_to_eye) > 1e-8:
            x = eye_to_eye.copy()
            norm_x = np.hypot(*x)
        else:
            # Last-resort default horizontal vector to avoid NaNs
            x = np.array([1.0, 0.0], dtype=np.float32)
            norm_x = 1.0
    x = x / norm_x
    x = x * max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    img = Image.fromarray(image)
    shrink = int(np.floor(qsize / transform_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, Image.Resampling.LANCZOS)
        quad /= shrink
        qsize /= shrink

    # Crop
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0), min(crop[2] + border, img.size[0]),
            min(crop[3] + border, img.size[1]))
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise ValueError(f"Invalid crop coordinates: left={crop[0]}, top={crop[1]}, right={crop[2]}, bottom={crop[3]}")
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]

    # Pad: reflect, then blur toward the border and blend to the median color
    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))),
           int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0), max(pad[2] - img.size[0] + border, 0),
           max(pad[3] - img.size[1] + border, 0))
    if max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')
        h, w, _ = img.shape
        y, x, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(1.0 - np.minimum(np.float32(x) / (pad[0] + 1e-12), np.float32(w - 1 - x) / (pad[2] + 1e-12)),
                          1.0 - np.minimum(np.float32(y) / (pad[1] + 1e-12), np.float32(h - 1 - y) / (pad[3] + 1e-12)))
        blur = qsize * 0.01
        img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGB')
        quad += pad[:2]

    # Transform
    quad_flat = (quad + 0.5).flatten()
    img = img.transform((transform_size, transform_size), Image.Transform.QUAD, quad_flat, Image.Resampling.BILINEAR)
    return np.array(img)


def read_image_opencv(image_path):
    """-> [H, W, 3] uint8 RGB"""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype('uint8')
