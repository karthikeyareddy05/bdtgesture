# AI Gesture Control

Cross-platform desktop application that provides full system control through hand gestures detected via webcam. Works on **macOS** (Apple Silicon compatible) and **Windows 10/11**.

---

## Features

| Gesture | Action |
|---|---|
| Index finger only | Move cursor |
| Thumb + index pinch | Left click (double-click if rapid) |
| Middle finger only | Right click |
| Index + middle (V sign) | Scroll (vertical movement) |
| Thumb + index apart | Volume control (distance = level) |
| Fist (all fingers closed) | System mute toggle |
| Thumb + index + middle | Brightness control |
| Index + ring | YouTube play/pause |
| Index + pinky | YouTube forward |
| Ring + pinky | YouTube backward |
| Middle + ring | YouTube fullscreen |
| Middle + pinky | YouTube mute |
| Thumb + middle + pinky | Mic mute/unmute |
| All five fingers open | App switch (Alt-Tab / Cmd-Tab) |
| Thumb + pinky (shaka) | Screenshot |

---

## Quick Start

### 1. Install dependencies

```bash
# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install core requirements
pip install -r requirements.txt

# Windows users — also install:
pip install pycaw comtypes wmi
```

### 2. Run

```bash
python main.py
```

With settings GUI:

```bash
python main.py --gui
```

Options:

```
--gui       Launch Tkinter settings panel
--camera N  Select webcam device index (default: 0)
--debug     Enable debug logging
```

### 3. Controls

- Press **q** or **ESC** in the camera window to quit.
- The HUD overlay shows FPS, detected gesture, volume %, and mute state.

---

## macOS Permissions

On macOS you must grant the following permissions in **System Settings > Privacy & Security**:

| Permission | Why |
|---|---|
| Camera | Webcam access for hand tracking |
| Accessibility | PyAutoGUI needs this to move the cursor and simulate clicks/keys |
| Screen Recording | Required for `pyautogui.screenshot()` |

If brightness control doesn't work, install the `brightness` CLI:

```bash
brew install brightness
```

---

## Project Structure

```
gesture_control/
├── main.py               # Entry point, main loop, HUD, dispatcher
├── gesture_detector.py   # MediaPipe hand analysis → Gesture enum
├── mouse_controller.py   # Smoothed cursor control via PyAutoGUI
├── system_controller.py  # Cross-platform volume/brightness/media
├── config.py             # All tunable parameters and constants
├── gui_panel.py          # Optional Tkinter settings panel
├── requirements.txt
└── README.md
```

---

## Building Executables

### Windows (.exe)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name GestureControl main.py
```

The executable will be in `dist/GestureControl.exe`.

### macOS (.app)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name GestureControl main.py
```

The app bundle will be in `dist/GestureControl.app`. You may need to sign it or allow it in Gatekeeper.

Alternatively, use `py2app`:

```bash
pip install py2app
# Create setup.py for py2app, then:
python setup.py py2app
```

---

## Configuration

All parameters are in `config.py`. Key sections:

- **CameraConfig** — resolution, FPS, device index
- **MediaPipeConfig** — detection/tracking confidence, model complexity
- **MouseConfig** — smoothing, dead-zone, frame margin, pinch threshold
- **GestureThresholds** — finger distances for each gesture type
- **CooldownConfig** — per-gesture debounce timers
- **OverlayConfig** — HUD visibility toggles, colours, font sizes

---

## Architecture

```
Webcam → OpenCV frame → MediaPipe Hands → GestureDetector → ActionDispatcher
                                                                  ↓
                                                         MouseController
                                                         SystemController
                                                         HUD overlay
```

The pipeline is single-threaded for simplicity and determinism. The optional GUI panel runs on a separate thread and pushes config updates via `app.update_config()`.

---

## License

MIT
