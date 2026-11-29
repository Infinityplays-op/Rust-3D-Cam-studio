Update: fixed rotary tool path not being generated correctly and added an option for spiral path

fixed pad shape too path not being properly generated when gerber files were loaded.

fixed UI laggy and slow when small step over and tool size values were selected.

# Rust 3D Relief & 2D/PCB CAM
<img width="1915" height="1003" alt="2026-11-28_07-10" src="https://github.com/user-attachments/assets/dda1db65-94a0-44c5-b3bd-8bfd87c0a0fc" />
<img width="1266" height="795" alt="2026-11-28_07-49" src="https://github.com/user-attachments/assets/186f2d6b-7444-4d4a-9cdd-2eca420817c4" />

A fast, standalone desktop CAM (Computer-Aided Manufacturing) application and GRBL/FluidNC G-code sender written in Rust. Built with an interactive OpenGL 3D toolpath simulator, multi-threaded R-tree drop-cutter geometry, and a 2D Euclidean Distance Transform engine.

## Features

* **3D Relief Finishing:** Multi-threaded ball-nose drop-cutter engine using an `rstar` spatial R-tree, adaptive scanline subdivision, and Ramer-Douglas-Peucker (RDP) path simplification. Supports `0°` parallel, `45°` diagonal, and `0°/90°` cross-hatch raster patterns.
* **3D Waterline Roughing:** Flat-endmill heightfield generation with configurable stock-to-leave, Z stepdown, and concentric offset clearing loops.
* **4-Axis Rotary Carving:** Continuous cylindrical toolpath generation with selectable model axis (`X`, `Y`, or `Z`) and `A` (degrees) or `Y`-mapped G-code output.
* **2D Pocket Milling:** Imports `.svg` (Inkscape) and `.dxf` vector files, automatically handling closed contours and interior islands via an Even-Odd rasterizer and 2D Euclidean Distance Transform.
* **PCB Trace Isolation, Cutout & Drilling:**
  * **Trace Isolation:** Parses KiCad RS-274X Gerber files (`.gbr`, `.gtl`, `.gbl`) and Inkscape `.svg` layouts to generate single or multi-pass V-bit isolation contours, including an X-mirror toggle for bottom layers.
  * **Board Cutout:** Perimeter routing with multi-pass Z stepdowns from `Edge.Cuts` Gerber or SVG files.
  * **Hole Drilling:** Parses KiCad Excellon drill files (`.drl`), optimizes hole order via nearest-neighbor routing, filters by drill tool (`T1`, `T2`, etc.), and emits GRBL-safe peck-drilling cycles.
* **Interactive 3D Viewport & Simulator:** Real-time 3D mesh and toolpath preview (`three-d` + `egui`) with scrubbable playback simulation.
* **Built-in GRBL / FluidNC Sender:** Direct USB serial streaming with character-counting RX buffer flow control, live DRO coordinates, jogging controls, zeroing, homing (`$H`), hold (`!`), resume (`~`), and soft reset (`Ctrl-X`).

## Building & Running

### Prerequisites
* [Rust & Cargo](https://rustup.rs) (2021 edition or newer)
* Linux serial port permissions (if connecting to a CNC controller over USB):
  ```bash
  sudo usermod -a -G dialout \$USER
  ```

### Compile and Launch
```bash
git clone https://github.com
cd rust_3D_relief_cam
cargo run --release
```

*(Note: `Cargo.toml` enables `opt-level = 2` for dev builds and `opt-level = 3` for dependencies so R-tree ray/drop-cutter math stays responsive even during debug builds.)*

## Safety Disclaimer

Always verify generated G-code in the 3D simulator and run an air-cut above your workpiece before machining. Ensure your Safe Z height, feed rates, plunge rates, and work zero (`G54`) match your machine's limits and tooling.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

