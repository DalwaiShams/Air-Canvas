"""
Hand tracking and gesture detection using MediaPipe.
"""

import collections
import enum
import math
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class Gesture(enum.Enum):
    """Supported hand gestures."""

    NONE = "NONE"
    DRAW = "DRAW"              # Index finger up
    HOVER = "HOVER"            # Index + Middle finger up (menu selection)
    ERASER = "ERASER"          # Open hand (4 fingers up)
    UNDO_ROCK = "UNDO_ROCK"    # Rock-on sign (Index + Pinky up)


class HandTracker:
    """Detects hand landmarks and translates finger positions into user gestures."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        buffer_size: int = 4,
    ):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.mp_draw = mp.solutions.drawing_utils
        # Ring buffer to debounce gesture transitions
        self.gesture_buffer = collections.deque(maxlen=buffer_size)

    def process_frame(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[List[Tuple[int, int]]], Gesture, float, bool]:
        """Processes a frame to find hand landmarks and current gesture."""
        height, width, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            self.gesture_buffer.append(Gesture.NONE)
            return None, Gesture.NONE, 999.0, False

        hand_landmarks = results.multi_hand_landmarks[0]
        lm_px: List[Tuple[int, int]] = []
        for lm in hand_landmarks.landmark:
            x_px = int(lm.x * width)
            y_px = int(lm.y * height)
            lm_px.append((x_px, y_px))

        # Check which fingers are extended
        index_up = lm_px[8][1] < lm_px[6][1]
        middle_up = lm_px[12][1] < lm_px[10][1]
        ring_up = lm_px[16][1] < lm_px[14][1]
        pinky_up = lm_px[20][1] < lm_px[18][1]

        # Classify gesture based on finger states
        if index_up and middle_up and ring_up and pinky_up:
            raw_gesture = Gesture.ERASER
        elif index_up and middle_up and not ring_up and not pinky_up:
            raw_gesture = Gesture.HOVER
        elif index_up and pinky_up and not middle_up and not ring_up:
            raw_gesture = Gesture.UNDO_ROCK
        elif index_up and not middle_up and not ring_up and not pinky_up:
            raw_gesture = Gesture.DRAW
        else:
            raw_gesture = Gesture.NONE

        # Debounce gesture changes across recent frames
        self.gesture_buffer.append(raw_gesture)
        counts = collections.Counter(self.gesture_buffer)
        debounced_gesture = counts.most_common(1)[0][0]

        # Distance between thumb and index finger (for pinch interaction)
        thumb_tip = lm_px[4]
        index_tip = lm_px[8]
        pinch_dist = math.hypot(
            thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1]
        )
        is_pinched = pinch_dist < 45.0

        return lm_px, debounced_gesture, pinch_dist, is_pinched
