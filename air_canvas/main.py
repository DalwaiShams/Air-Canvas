"""
CLI runner for Air Canvas.
"""

from air_canvas.app import AirCanvasApp


def main() -> None:
    """Initializes and runs the Air Canvas application."""
    app = AirCanvasApp()
    app.run()


if __name__ == "__main__":
    main()
