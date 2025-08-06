# Pixeltovoxelprojector
Projects motion of pixels to a voxel

# Voxel Detection System

This project is a Real-Time Multi-Camera Voxel Grid Visualization System. It uses multiple cameras to detect motion and visualize voxel grids in real time, with a GUI for interaction and calibration.

## Features
- Multi-camera support (configurable indices)
- Real-time voxel grid processing and visualization
- Motion detection and bounding box tracking
- Camera calibration system
- GUI built with DearPyGui
- Modular and extensible architecture

## Requirements
- Python 3.8+
- OpenCV
- DearPyGui
- PyVista
- NumPy

## Quick Start
1. Clone the repository:
   ```bash
   git clone https://github.com/rahul-rwat/voxel-detection.git
   cd voxel-detection
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the main application:
   ```bash
   python main.py
   ```

## Configuration
- Camera indices and other system parameters can be set in `main.py` (see `SystemConfig`).
- Calibration data is saved/loaded from `config/calibration.json`.

## Project Structure
- `main.py` - Main entry point
- `src/` - Core modules (camera, voxel, motion, GUI, etc.)
- `build/`, `fits/`, `static/` - Supporting directories

## License
MIT License
