# Air Canvas 🎨🖐️

A real-time computer vision drawing application that lets you paint in the air using hand gestures over your webcam.

Built with **Python**, **OpenCV**, **MediaPipe**, and **NumPy**.

---

## Features

- 🖐️ **Hand Gesture Control**: Draw, select tools, erase, and undo using natural hand gestures.
- 🖌️ **Smooth Drawing**: Exponential Moving Average (EMA) filtering removes hand jitter for clean lines.
- 📐 **Shape Dragging**: Drag and drop lines, rectangles, and circles with live previews.
- 🎨 **Top Menu Bar**: Floating UI cards for switching brush tools, shapes, colors, and brush size.
- ⏳ **Hover Selection**: Hover your finger over buttons to trigger menu selections hands-free.
- ↩️ **Undo & Clear**: Snapshot undo stack so you can roll back mistakes anytime.

---

## Project Structure

```text
Air-Canvas/
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions workflow
├── .gitignore                 # Git ignore file
├── LICENSE                    # MIT License
├── README.md                  # Project overview & guide
├── pyproject.toml             # Package metadata
├── requirements.txt           # Python dependencies
├── air_canvas/                # Main Python package
│   ├── __init__.py            # Package initialization
│   ├── __main__.py            # Entry point (`python -m air_canvas`)
│   ├── app.py                 # Application controller loop
│   ├── canvas.py              # Canvas state & drawing logic
│   ├── hand_tracker.py        # MediaPipe hand tracking & gestures
│   ├── ui.py                  # Menu rendering & button controls
│   ├── utils.py               # Math & drawing helper functions
│   └── main.py                # Main runner
├── tests/                     # Unit test suite
│   ├── __init__.py
│   └── test_canvas.py         # Headless tests
├── assets/                    # Screenshots & demo assets
└── docs/                      # Documentation
    └── GESTURES.md            # Gesture reference guide
```

---

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/Air-Canvas.git
   cd Air-Canvas
   ```

2. **Create a virtual environment**:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Launch the app with any of the following commands:

```bash
# Main script runner
python main.py

# Package module runner
python -m air_canvas
```

### Controls & Gestures

| Gesture | Action |
| :--- | :--- |
| **Index Finger UP** | Draw freehand or drag shapes |
| **Index + Middle UP** | Hover over top menu buttons to select tools |
| **Open Hand (4 Fingers)** | Eraser |
| **Rock-On (Index + Pinky)** | Undo |

### Keyboard Shortcuts

- `ESC` or `q`: Quit
- `c`: Clear canvas
- `u`: Undo
- `+` / `-`: Change brush size

---

## Running Tests

Run the headless unit test suite:

```bash
python -m unittest discover tests
```

---

## License

This project is licensed under the [MIT License](LICENSE).
