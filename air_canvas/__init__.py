"""
Air Canvas - A hands-free virtual drawing application using OpenCV and MediaPipe.
"""

from air_canvas.app import AirCanvasApp
from air_canvas.canvas import CanvasManager
from air_canvas.hand_tracker import Gesture, HandTracker
from air_canvas.ui import Button, UIManager
from air_canvas.utils import EMAFilter

__version__ = "1.0.0"

__all__ = [
    "AirCanvasApp",
    "CanvasManager",
    "HandTracker",
    "EMAFilter",
    "Gesture",
    "Button",
    "UIManager",
]
