"""
Headless unit tests for Air Canvas modules.
"""

import unittest
import numpy as np
import cv2
from air_canvas import EMAFilter, HandTracker, UIManager, CanvasManager, Gesture, Button


class TestAirCanvas(unittest.TestCase):

    def test_ema_filter(self):
        """Test smoothing calculation and reset."""
        ema = EMAFilter(alpha=0.5)
        self.assertIsNone(ema.smoothed)

        # Initial coordinate filtering
        p1 = ema.filter((100, 200))
        self.assertEqual(p1, (100, 200))

        # Smoothed coordinate filtering
        p2 = ema.filter((200, 400))
        self.assertEqual(p2, (150, 300))

        ema.reset()
        self.assertIsNone(ema.smoothed)

    def test_canvas_manager_operations(self):
        """Test canvas initialization, drawing strokes, and undo functionality."""
        cm = CanvasManager(max_undo=5)
        height, width = 720, 1280
        cm.initialize_canvas(height, width)

        self.assertIsNotNone(cm.canvas)
        self.assertEqual(cm.canvas.shape, (720, 1280, 3))

        # Push snapshot and draw stroke
        cm.push_undo_snapshot()
        cm.draw_stroke((100, 100), (0, 0, 255), thickness=10)
        cm.draw_stroke((200, 200), (0, 0, 255), thickness=10)

        # Non-black pixels should exist after drawing
        canvas_gray = cv2.cvtColor(cm.canvas, cv2.COLOR_BGR2GRAY)
        self.assertTrue(np.count_nonzero(canvas_gray) > 0)

        # Undo stroke
        success = cm.undo()
        self.assertTrue(success)
        canvas_gray_after = cv2.cvtColor(cm.canvas, cv2.COLOR_BGR2GRAY)
        self.assertEqual(np.count_nonzero(canvas_gray_after), 0)

    def test_solid_ink_blending(self):
        """Test bitwise blending of drawn ink over a background frame."""
        cm = CanvasManager()
        h, w = 480, 640
        cm.initialize_canvas(h, w)

        # White background frame
        live_frame = np.full((h, w, 3), 255, dtype=np.uint8)

        # Draw red line
        cv2.line(cm.canvas, (50, 50), (200, 50), (0, 0, 255), 10)

        blended = cm.composite_solid_ink(live_frame)
        self.assertEqual(blended.shape, live_frame.shape)

        # Pixel on the drawn line should be red (BGR: 0, 0, 255)
        pixel = blended[50, 100]
        np.testing.assert_array_equal(pixel, [0, 0, 255])

        # Pixel outside drawn line should stay white (BGR: 255, 255, 255)
        pixel_bg = blended[300, 300]
        np.testing.assert_array_equal(pixel_bg, [255, 255, 255])

    def test_ui_manager_hover_interaction(self):
        """Test UI initialization and hover dwell button selection."""
        ui = UIManager(header_height=110, dwell_time_sec=0.1)
        ui.init_layout(1280)

        self.assertTrue(len(ui.buttons) > 0)

        eraser_btn = next((b for b in ui.buttons if b.id == "tool_eraser"), None)
        self.assertIsNotNone(eraser_btn)

        cx = (eraser_btn.x1 + eraser_btn.x2) // 2
        cy = (eraser_btn.y1 + eraser_btn.y2) // 2

        action, progress = ui.update_hover((cx, cy), is_hover_mode=True)
        self.assertIsNone(action)

        import time
        time.sleep(0.15)
        action, progress = ui.update_hover((cx, cy), is_hover_mode=True)
        self.assertEqual(action, "ERASER")
        self.assertEqual(ui.active_tool, "ERASER")

    def test_hand_tracker_empty_frame(self):
        """Test hand tracker behavior on blank input frames."""
        tracker = HandTracker()
        empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        landmarks, gesture, pinch_dist, is_pinched = tracker.process_frame(empty_frame)

        self.assertIsNone(landmarks)
        self.assertEqual(gesture, Gesture.NONE)
        self.assertFalse(is_pinched)


if __name__ == "__main__":
    unittest.main()
