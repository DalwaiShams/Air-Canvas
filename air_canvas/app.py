"""
Main application loop and controller for Air Canvas.
"""

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from air_canvas.canvas import CanvasManager
from air_canvas.hand_tracker import Gesture, HandTracker
from air_canvas.ui import UIManager
from air_canvas.utils import EMAFilter


class AirCanvasApp:
    """Main application loop managing webcam input, gestures, UI, and drawing."""

    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.hand_tracker = HandTracker()
        self.ema_filter = EMAFilter(alpha=0.5)
        self.ui_manager = UIManager()
        self.canvas_manager = CanvasManager()

        # Active shape drag points
        self.shape_start_pt: Optional[Tuple[int, int]] = None
        self.shape_curr_pt: Optional[Tuple[int, int]] = None

        # Cooldowns and notifications
        self.undo_cooldown: float = 0.0
        self.undo_notification_time: float = 0.0

    def trigger_undo(self, source: str = "User") -> bool:
        """Triggers canvas undo action and updates HUD timer."""
        success = self.canvas_manager.undo()
        if success:
            self.undo_notification_time = time.time()
            print(f"[INFO] Undo triggered via {source}.")
        return success

    def run(self) -> None:
        """Launches the application loop."""
        print("==================================================")
        print("                 AIR CANVAS                       ")
        print("==================================================")
        print("Gestures:")
        print("  - Index Finger UP: Draw / Drag Shape")
        print("  - Index + Middle UP: Hover over Menu Buttons")
        print("  - Open Hand (4 Fingers): Eraser")
        print("  - Rock-On (Index + Pinky): Undo")
        print("Hotkeys: [ESC/Q] Quit | [C] Clear | [U] Undo | [+/-] Brush Size")
        print("--------------------------------------------------")

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[ERROR] Could not access webcam. Please check your camera connection.")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        cv2.namedWindow("Air Canvas", cv2.WINDOW_AUTOSIZE)

        while True:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                print("[WARNING] Failed to capture camera frame.")
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape
            self.canvas_manager.initialize_canvas(height, width)

            landmarks, gesture, pinch_dist, is_pinched = self.hand_tracker.process_frame(frame)
            cursor_pt: Optional[Tuple[int, int]] = None

            if landmarks:
                raw_cursor = landmarks[8]
                cursor_pt = self.ema_filter.filter(raw_cursor)

                # Draw fingertip position indicator
                cv2.circle(frame, cursor_pt, 6, (0, 255, 255), -1)
                cv2.circle(frame, cursor_pt, 10, (255, 255, 255), 1)
            else:
                self.ema_filter.reset()
                self.canvas_manager.prev_point = None
                self.shape_start_pt = None
                self.shape_curr_pt = None

            # Handle UI hover selections
            triggered_action, hover_progress = self.ui_manager.update_hover(
                cursor_pt, gesture == Gesture.HOVER
            )

            if triggered_action:
                if triggered_action == "CLEAR":
                    self.canvas_manager.clear()
                elif triggered_action == "UNDO":
                    self.trigger_undo("Menu Button")

            # Handle Undo gesture (with 1.2s cooldown to prevent accidental repeated undos)
            now = time.time()
            if gesture == Gesture.UNDO_ROCK and (now - self.undo_cooldown) > 1.2:
                if self.trigger_undo("Rock Gesture"):
                    self.undo_cooldown = now

            # Drawing state machine
            is_in_drawing_area = cursor_pt and not (cursor_pt[1] < self.ui_manager.header_height)

            if is_in_drawing_area:
                if self.ui_manager.active_tool == "ERASER" or gesture == Gesture.ERASER:
                    self.canvas_manager.draw_stroke(
                        cursor_pt,
                        self.ui_manager.active_color,
                        self.ui_manager.brush_size,
                        is_eraser=True,
                    )
                    self.shape_start_pt = None
                    self.shape_curr_pt = None

                elif gesture == Gesture.DRAW or is_pinched:
                    if self.ui_manager.active_shape == "FREEHAND":
                        self.canvas_manager.draw_stroke(
                            cursor_pt,
                            self.ui_manager.active_color,
                            self.ui_manager.brush_size,
                            is_eraser=False,
                        )
                    else:
                        # Vector shape creation (drag start to current point)
                        if self.shape_start_pt is None:
                            self.shape_start_pt = cursor_pt
                            self.canvas_manager.push_undo_snapshot()

                        self.shape_curr_pt = cursor_pt
                else:
                    # Finger lifted -> commit shape if one was being drawn
                    if self.shape_start_pt is not None and self.shape_curr_pt is not None:
                        self.canvas_manager.draw_shape(
                            self.canvas_manager.canvas,
                            self.shape_start_pt,
                            self.shape_curr_pt,
                            self.ui_manager.active_shape,
                            self.ui_manager.active_color,
                            self.ui_manager.brush_size,
                        )
                    self.shape_start_pt = None
                    self.shape_curr_pt = None
                    self.canvas_manager.prev_point = None
            else:
                if self.shape_start_pt is not None and self.shape_curr_pt is not None:
                    self.canvas_manager.draw_shape(
                        self.canvas_manager.canvas,
                        self.shape_start_pt,
                        self.shape_curr_pt,
                        self.ui_manager.active_shape,
                        self.ui_manager.active_color,
                        self.ui_manager.brush_size,
                    )
                self.shape_start_pt = None
                self.shape_curr_pt = None
                self.canvas_manager.prev_point = None

            # Blend canvas with camera frame
            output_frame = self.canvas_manager.composite_solid_ink(frame)

            # Draw live shape preview while dragging
            if self.shape_start_pt is not None and self.shape_curr_pt is not None:
                self.canvas_manager.draw_shape(
                    output_frame,
                    self.shape_start_pt,
                    self.shape_curr_pt,
                    self.ui_manager.active_shape,
                    self.ui_manager.active_color,
                    self.ui_manager.brush_size,
                )
                cv2.circle(output_frame, self.shape_start_pt, 4, (255, 255, 255), -1)

            # Render UI controls & HUD
            output_frame = self.ui_manager.draw_ui(output_frame, cursor_pt, hover_progress)

            # Render Undo feedback toast banner
            if time.time() - self.undo_notification_time < 0.9:
                toast_w, toast_h = 220, 45
                tx1 = (width - toast_w) // 2
                ty1 = self.ui_manager.header_height + 15
                cv2.rectangle(output_frame, (tx1, ty1), (tx1 + toast_w, ty1 + toast_h), (30, 30, 180), -1)
                cv2.rectangle(output_frame, (tx1, ty1), (tx1 + toast_w, ty1 + toast_h), (255, 255, 255), 2)
                cv2.putText(
                    output_frame,
                    "ACTION: UNDO",
                    (tx1 + 25, ty1 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Air Canvas", output_frame)

            # Keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                print("[INFO] Exiting Air Canvas.")
                break
            elif key == ord("c") or key == ord("C"):
                self.canvas_manager.clear()
            elif key == ord("u") or key == ord("U"):
                self.trigger_undo("Keyboard 'U'")
            elif key == ord("=") or key == ord("+"):
                self.ui_manager.brush_size = min(40, self.ui_manager.brush_size + 2)
            elif key == ord("-") or key == ord("_"):
                self.ui_manager.brush_size = max(2, self.ui_manager.brush_size - 2)

        self.cleanup()

    def cleanup(self) -> None:
        """Release camera and close display windows."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and windows closed.")
