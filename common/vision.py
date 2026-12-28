"""Small colour-space helpers shared by the detectors.

mss grabs are BGRA; OpenCV works in BGR.
"""
import cv2
import numpy as np


def to_bgr(frame: np.ndarray) -> np.ndarray:
    """BGRA grab -> BGR. A frame that is already BGR passes through."""
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR) if frame.shape[2] == 4 else frame


def to_gray(crop: np.ndarray) -> np.ndarray:
    """Gray, BGR or BGRA crop -> single-channel gray."""
    if crop.ndim == 2:
        return crop
    if crop.shape[2] == 4:
        return cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def hsv_mask(hsv: np.ndarray, low, high) -> np.ndarray:
    return cv2.inRange(hsv, np.array(low), np.array(high))
