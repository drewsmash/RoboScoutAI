"""OpenCV 4.x / 5.x compatibility shims.

One function per API that changed between the two majors, so call sites stay
version-agnostic and 4.x keeps its exact old code path.
"""
from __future__ import annotations

import cv2


def undistort_points_iter(src, K, D, R, P, criteria):
    """Iterative point undistortion with explicit termination criteria.

    OpenCV 4.x exposes this as ``cv2.undistortPointsIter``; 5.x removed that name
    and folded ``criteria`` into ``cv2.undistortPoints``.
    """
    fn = getattr(cv2, "undistortPointsIter", None)
    if fn is not None:
        return fn(src, K, D, R, P, criteria)
    return cv2.undistortPoints(src, K, D, R=R, P=P, criteria=criteria)
