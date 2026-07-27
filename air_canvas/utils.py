"""
Helper functions for coordinate smoothing and UI drawing.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class EMAFilter:
    """Smoothes hand landmark movement to reduce cursor jitter."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.smoothed: Optional[Tuple[float, float]] = None

    def filter(self, pt: Tuple[int, int]) -> Tuple[int, int]:
        """Apply exponential moving average to (x, y) coordinates."""
        if self.smoothed is None:
            self.smoothed = (float(pt[0]), float(pt[1]))
        else:
            x = self.alpha * pt[0] + (1.0 - self.alpha) * self.smoothed[0]
            y = self.alpha * pt[1] + (1.0 - self.alpha) * self.smoothed[1]
            self.smoothed = (x, y)
        return (int(round(self.smoothed[0])), int(round(self.smoothed[1])))

    def reset(self) -> None:
        """Reset smoothed state when hand leaves the frame."""
        self.smoothed = None


def draw_rounded_rectangle(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 12,
    thickness: int = -1,
) -> None:
    """Draw a rectangle with rounded corners using OpenCV primitives."""
    x1, y1 = pt1
    x2, y2 = pt2
    w = x2 - x1
    h = y2 - y1
    radius = min(radius, w // 2, h // 2)

    if thickness == -1:
        # Filled rounded rectangle
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1)
    else:
        # Outline rounded rectangle
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)

        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_glow_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    glow_color: Tuple[int, int, int] = (100, 230, 140),
    radius: int = 10,
) -> None:
    """Highlights active UI elements with a subtle glow border."""
    x1, y1 = pt1
    x2, y2 = pt2
    draw_rounded_rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), glow_color, radius + 2, thickness=2)
    draw_rounded_rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 255, 255), radius, thickness=1)
