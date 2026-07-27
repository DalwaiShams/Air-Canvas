"""
Canvas management, stroke drawing, undo history, and frame blending.
"""

import collections
import math
from typing import Optional, Tuple

import cv2
import numpy as np


class CanvasManager:
    """Manages the drawing canvas, undo history, and frame composite blending."""

    def __init__(self, max_undo: int = 20):
        self.canvas: Optional[np.ndarray] = None
        self.undo_stack = collections.deque(maxlen=max_undo)
        self.prev_point: Optional[Tuple[int, int]] = None

    def initialize_canvas(self, height: int, width: int) -> None:
        """Initializes a blank black canvas matching camera resolution."""
        if self.canvas is None or self.canvas.shape[:2] != (height, width):
            self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
            self.undo_stack.clear()
            self.prev_point = None

    def push_undo_snapshot(self) -> None:
        """Saves a snapshot of the current canvas state before a new stroke starts."""
        if self.canvas is not None:
            self.undo_stack.append(self.canvas.copy())

    def undo(self) -> bool:
        """Restores the canvas to the previous snapshot."""
        if self.undo_stack:
            self.canvas = self.undo_stack.pop()
            self.prev_point = None
            return True
        return False

    def clear(self) -> None:
        """Clears the canvas while saving an undo snapshot."""
        if self.canvas is not None:
            self.push_undo_snapshot()
            self.canvas.fill(0)
            self.prev_point = None

    def draw_stroke(
        self,
        curr_point: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int,
        is_eraser: bool = False,
    ) -> None:
        """Draws a continuous line segment between smoothed points."""
        if self.canvas is None:
            return

        if self.prev_point is None:
            self.push_undo_snapshot()

        draw_color = (0, 0, 0) if is_eraser else color
        line_thickness = thickness * 3 if is_eraser else thickness

        if self.prev_point is not None:
            cv2.line(
                self.canvas,
                self.prev_point,
                curr_point,
                draw_color,
                line_thickness,
                cv2.LINE_AA,
            )
            cv2.circle(self.canvas, curr_point, line_thickness // 2, draw_color, -1)
        else:
            cv2.circle(self.canvas, curr_point, line_thickness // 2, draw_color, -1)

        self.prev_point = curr_point

    def draw_shape(
        self,
        target_img: np.ndarray,
        start_pt: Tuple[int, int],
        end_pt: Tuple[int, int],
        shape_type: str,
        color: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        """Draws geometric shapes (LINE, RECTANGLE, CIRCLE) on the target image."""
        if shape_type == "LINE":
            cv2.line(target_img, start_pt, end_pt, color, thickness, cv2.LINE_AA)
        elif shape_type == "RECTANGLE":
            cv2.rectangle(target_img, start_pt, end_pt, color, thickness, cv2.LINE_AA)
        elif shape_type == "CIRCLE":
            radius = int(math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]))
            cv2.circle(target_img, start_pt, radius, color, thickness, cv2.LINE_AA)

    def composite_solid_ink(self, frame: np.ndarray) -> np.ndarray:
        """Blends drawn canvas ink seamlessly over the live webcam frame using OpenCV bitwise logic."""
        if self.canvas is None:
            return frame

        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(canvas_gray, 5, 255, cv2.THRESH_BINARY_INV)
        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        combined_frame = cv2.bitwise_or(frame_bg, self.canvas)
        return combined_frame
