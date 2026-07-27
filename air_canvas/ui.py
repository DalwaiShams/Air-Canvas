"""
UI rendering engine for top menu cards, buttons, color swatches, and status HUD.
"""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from air_canvas.utils import draw_glow_rect, draw_rounded_rectangle


@dataclass
class Button:
    """Represents an interactive UI button in the menu bar."""

    id: str
    label: str
    category: str  # 'tool', 'shape', 'color', 'size', 'action'
    x1: int
    y1: int
    x2: int
    y2: int
    color: Tuple[int, int, int]
    value: str
    icon_type: str = ""

    def contains(self, px: int, py: int) -> bool:
        """Check if point (px, py) is inside the button bounding box."""
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2


class UIManager:
    """Manages menu layout, hover selection timing, and HUD overlay rendering."""

    def __init__(self, header_height: int = 125, dwell_time_sec: float = 0.60):
        self.header_height = header_height
        self.dwell_time_sec = dwell_time_sec

        self.hover_button_id: Optional[str] = None
        self.hover_start_time: float = 0.0
        self.buttons: List[Button] = []
        self.card_bounds: List[Tuple[str, int, int, int, int]] = []  # (title, x1, y1, x2, y2)

        # Default application states
        self.active_tool: str = "BRUSH"
        self.active_shape: str = "FREEHAND"
        self.active_color: Tuple[int, int, int] = (50, 20, 220)  # Default Red (BGR)
        self.active_color_name: str = "RED"
        self.brush_size: int = 6
        self.last_frame_width: int = 0

        # Color palette
        self.color_palette: Dict[str, Tuple[int, int, int]] = {
            "RED": (50, 20, 220),
            "GREEN": (90, 180, 20),
            "BLUE": (210, 80, 30),
            "YELLOW": (20, 210, 240),
            "PURPLE": (180, 30, 140),
            "TEAL": (150, 150, 0),
            "CORAL": (80, 120, 250),
            "BLACK": (15, 15, 15),
        }

    def init_layout(self, frame_width: int) -> None:
        """Dynamically builds menu cards based on camera width."""
        self.buttons.clear()
        self.card_bounds.clear()
        self.last_frame_width = frame_width

        margin_x = 15
        card_y1 = 10
        card_y2 = self.header_height - 10

        card_configs = [
            ("Tools", 140),
            ("Shapes", 250),
            ("Colors", 380),
            ("Size", 200),
            ("Actions", 150),
        ]

        total_desired_w = sum(w for _, w in card_configs)
        num_cards = len(card_configs)
        card_gap = max(8, (frame_width - (2 * margin_x) - total_desired_w) // (num_cards - 1))

        cur_x = margin_x

        for title, w in card_configs:
            x1 = cur_x
            x2 = cur_x + w
            self.card_bounds.append((title, x1, card_y1, x2, card_y2))

            btn_size = 40
            btn_y1 = card_y1 + 28
            btn_y2 = btn_y1 + btn_size

            if title == "Tools":
                bx1 = x1 + 14
                self.buttons.append(Button("tool_brush", "Brush", "tool", bx1, btn_y1, bx1 + btn_size, btn_y2, (45, 50, 58), "BRUSH", "brush"))
                bx2 = bx1 + btn_size + 14
                self.buttons.append(Button("tool_eraser", "Eraser", "tool", bx2, btn_y1, bx2 + btn_size, btn_y2, (45, 50, 58), "ERASER", "eraser"))

            elif title == "Shapes":
                labels = [("Freehand", "FREEHAND", "freehand"), ("Line", "LINE", "line"), ("Rect", "RECTANGLE", "rect"), ("Circle", "CIRCLE", "circle")]
                sx = x1 + 12
                for label, val, icon in labels:
                    self.buttons.append(Button(f"shape_{val.lower()}", label, "shape", sx, btn_y1, sx + btn_size, btn_y2, (45, 50, 58), val, icon))
                    sx += btn_size + 14

            elif title == "Colors":
                cx = x1 + 22
                cy = card_y1 + 52
                for name, bgr in self.color_palette.items():
                    self.buttons.append(Button(f"color_{name.lower()}", "", "color", cx - 16, cy - 16, cx + 16, cy + 16, bgr, name, "color_circle"))
                    cx += 42

            elif title == "Size":
                sl_x1 = x1 + 15
                sl_x2 = x2 - 15
                sl_mid = (sl_x1 + sl_x2) // 2
                self.buttons.append(Button("size_dec", "", "size", sl_x1, btn_y1, sl_mid, btn_y2 + 10, (0, 0, 0), "DEC", "slider_dec"))
                self.buttons.append(Button("size_inc", "", "size", sl_mid + 1, btn_y1, sl_x2, btn_y2 + 10, (0, 0, 0), "INC", "slider_inc"))

            elif title == "Actions":
                ax1 = x1 + 14
                self.buttons.append(Button("action_undo", "Undo", "action", ax1, btn_y1, ax1 + btn_size, btn_y2, (45, 50, 58), "UNDO", "undo"))
                ax2 = ax1 + btn_size + 14
                self.buttons.append(Button("action_clear", "Clear", "action", ax2, btn_y1, ax2 + btn_size, btn_y2, (45, 50, 58), "CLEAR", "clear"))

            cur_x += w + card_gap

    def update_hover(
        self, cursor_pt: Optional[Tuple[int, int]], is_hover_mode: bool
    ) -> Tuple[Optional[str], float]:
        """Tracks cursor hover time over buttons and activates them when held long enough."""
        if not is_hover_mode or cursor_pt is None:
            self.hover_button_id = None
            self.hover_start_time = 0.0
            return None, 0.0

        cx, cy = cursor_pt
        hovered_btn: Optional[Button] = None

        for btn in self.buttons:
            if btn.contains(cx, cy):
                hovered_btn = btn
                break

        if hovered_btn is None:
            self.hover_button_id = None
            self.hover_start_time = 0.0
            return None, 0.0

        now = time.time()
        if self.hover_button_id != hovered_btn.id:
            self.hover_button_id = hovered_btn.id
            self.hover_start_time = now
            return None, 0.0

        elapsed = now - self.hover_start_time
        progress = min(1.0, elapsed / self.dwell_time_sec)

        if elapsed >= self.dwell_time_sec:
            self._apply_button_action(hovered_btn)
            self.hover_start_time = now + 0.45
            return hovered_btn.value, 1.0

        return None, progress

    def _apply_button_action(self, btn: Button) -> None:
        """Updates active settings based on pressed button."""
        if btn.category == "tool":
            self.active_tool = btn.value
        elif btn.category == "shape":
            self.active_shape = btn.value
            self.active_tool = "BRUSH"
        elif btn.category == "color":
            self.active_color_name = btn.value
            self.active_color = self.color_palette[btn.value]
            self.active_tool = "BRUSH"
        elif btn.category == "size":
            if btn.value == "DEC":
                self.brush_size = max(2, self.brush_size - 2)
            elif btn.value == "INC":
                self.brush_size = min(40, self.brush_size + 2)

    def draw_ui(self, frame: np.ndarray, cursor_pt: Optional[Tuple[int, int]], hover_progress: float) -> np.ndarray:
        """Draws top menu bar cards, buttons, color choices, and bottom status bar."""
        h, w, _ = frame.shape
        if not self.buttons or self.last_frame_width != w:
            self.init_layout(w)

        # Translucent dark cards background
        overlay = frame.copy()
        for title, x1, y1, x2, y2 in self.card_bounds:
            draw_rounded_rectangle(overlay, (x1, y1), (x2, y2), (32, 36, 44), radius=14, thickness=-1)
            draw_rounded_rectangle(overlay, (x1, y1), (x2, y2), (65, 72, 85), radius=14, thickness=1)

        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

        # Render section titles
        for title, x1, y1, x2, y2 in self.card_bounds:
            cv2.putText(frame, title, (x1 + 14, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 235), 1, cv2.LINE_AA)

        # Render menu buttons
        for btn in self.buttons:
            if btn.icon_type == "color_circle":
                cx = (btn.x1 + btn.x2) // 2
                cy = (btn.y1 + btn.y2) // 2
                is_active = self.active_color_name == btn.value

                if is_active:
                    cv2.circle(frame, (cx, cy), 17, (100, 230, 140), 2, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), 15, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.circle(frame, (cx, cy), 13, btn.color, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 13, (60, 60, 60), 1, cv2.LINE_AA)

            elif btn.icon_type in ["slider_dec", "slider_inc"]:
                if btn.icon_type == "slider_dec":
                    card_info = next((c for c in self.card_bounds if c[0] == "Size"), None)
                    if card_info:
                        _, cx1, cy1, cx2, cy2 = card_info
                        sl_x1 = cx1 + 25
                        sl_x2 = cx2 - 25
                        sl_y = cy1 + 48

                        cv2.line(frame, (sl_x1, sl_y), (sl_x2, sl_y), (70, 75, 85), 4, cv2.LINE_AA)

                        ratio = (self.brush_size - 2) / 38.0
                        handle_x = int(sl_x1 + ratio * (sl_x2 - sl_x1))
                        cv2.line(frame, (sl_x1, sl_y), (handle_x, sl_y), (100, 230, 140), 4, cv2.LINE_AA)

                        cv2.circle(frame, (handle_x, sl_y), 7, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(frame, (handle_x, sl_y), 8, (40, 45, 55), 1, cv2.LINE_AA)

                        lbl = f"{self.brush_size}px"
                        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                        cv2.putText(frame, lbl, ((cx1 + cx2 - tw) // 2, cy1 + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 215), 1, cv2.LINE_AA)
            else:
                is_active = False
                if btn.category == "tool" and self.active_tool == btn.value:
                    is_active = True
                elif btn.category == "shape" and self.active_shape == btn.value and self.active_tool == "BRUSH":
                    is_active = True

                bg_color = (25, 28, 35) if is_active else (48, 54, 64)
                draw_rounded_rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), bg_color, radius=10, thickness=-1)
                draw_rounded_rectangle(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), (75, 82, 94), radius=10, thickness=1)

                if is_active:
                    draw_glow_rect(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), glow_color=(100, 230, 140), radius=10)

                self._draw_vector_icon(frame, btn.icon_type, (btn.x1 + btn.x2) // 2, (btn.y1 + btn.y2) // 2, (240, 245, 255))

                if btn.label:
                    font_scale = 0.38
                    (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    tx = btn.x1 + (btn.x2 - btn.x1 - tw) // 2
                    ty = btn.y2 + 16
                    cv2.putText(frame, btn.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (190, 195, 205), 1, cv2.LINE_AA)

            # Hover dwell progress indicator
            if self.hover_button_id == btn.id and hover_progress > 0.0:
                prog_w = int((btn.x2 - btn.x1) * hover_progress)
                cv2.rectangle(frame, (btn.x1, btn.y2 - 3), (btn.x1 + prog_w, btn.y2), (0, 255, 255), -1)

        # Bottom status bar
        hud_y = h - 35
        cv2.rectangle(frame, (10, hud_y - 5), (w - 10, h - 10), (20, 20, 25), -1)
        cv2.rectangle(frame, (10, hud_y - 5), (w - 10, h - 10), (80, 80, 90), 1)

        status_str = f"MODE: {self.active_tool} | SHAPE: {self.active_shape} | SIZE: {self.brush_size}px"
        cv2.putText(frame, status_str, (25, hud_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.putText(frame, f"COLOR ({self.active_color_name}):", (w - 220, hud_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (w - 65, hud_y + 2), (w - 30, hud_y + 18), self.active_color, -1)
        cv2.rectangle(frame, (w - 65, hud_y + 2), (w - 30, hud_y + 18), (255, 255, 255), 1)

        return frame

    def _draw_vector_icon(self, img: np.ndarray, icon_type: str, cx: int, cy: int, color: Tuple[int, int, int]) -> None:
        """Draw simple vector icons inside buttons."""
        if icon_type == "brush":
            cv2.line(img, (cx - 7, cy + 7), (cx + 5, cy - 5), color, 3, cv2.LINE_AA)
            cv2.circle(img, (cx + 7, cy - 7), 3, color, -1, cv2.LINE_AA)
        elif icon_type == "eraser":
            cv2.rectangle(img, (cx - 8, cy - 6), (cx + 8, cy + 6), color, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 3, cy - 6), (cx - 3, cy + 6), color, 1, cv2.LINE_AA)
        elif icon_type == "freehand":
            pts = np.array([[cx - 9, cy + 5], [cx - 3, cy - 7], [cx + 3, cy + 7], [cx + 9, cy - 5]], np.int32)
            cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
        elif icon_type == "line":
            cv2.line(img, (cx - 8, cy + 8), (cx + 8, cy - 8), color, 2, cv2.LINE_AA)
        elif icon_type == "rect":
            cv2.rectangle(img, (cx - 8, cy - 7), (cx + 8, cy + 7), color, 2, cv2.LINE_AA)
        elif icon_type == "circle":
            cv2.circle(img, (cx, cy), 8, color, 2, cv2.LINE_AA)
        elif icon_type == "undo":
            cv2.ellipse(img, (cx + 2, cy), (7, 6), 0, 120, 360, color, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 5, cy - 4), (cx - 9, cy), color, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 5, cy + 4), (cx - 9, cy), color, 2, cv2.LINE_AA)
        elif icon_type == "clear":
            cv2.rectangle(img, (cx - 6, cy - 3), (cx + 6, cy + 7), color, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 8, cy - 4), (cx + 8, cy - 4), color, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 3, cy - 7), (cx + 3, cy - 7), color, 2, cv2.LINE_AA)
