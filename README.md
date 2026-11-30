Update: fixed rotary tool path not being generated correctly and added an option for spiral path

fixed pad shape too path not being properly generated when gerber files were loaded.

fixed UI laggy and slow when small step over and tool size values were selected.

# Rust 3D Relief & 2D/PCB CAM
<img width="1279" height="827" alt="2026-11-29_15-06" src="https://github.com/user-attachments/assets/3f895b38-086a-4f53-997f-feafbbc0ae6b" />
<img width="1277" height="820" alt="2026-11-29_15-03" src="https://github.com/user-attachments/assets/363f9aa6-23fc-412c-96b1-7b21a96a63a0" />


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

This project is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)** — see the [LICENSE](LICENSE) file for details.

### What this means
* **Free to use, study, and modify:** You can run, inspect, and adapt this software for any purpose.
* **Must stay open source:** If you distribute compiled binaries or modified versions of this software, you must make the complete corresponding source code available under the same **GPL-3.0-or-later** license.
* **No warranty:** This software is distributed in the hope that it will be useful, but without any warranty.

### License History & Third-Party Notices
* Releases prior to **v0.2.0** *(update this version number if needed)* were distributed under the previous license terms; all subsequent commits and releases are governed by **GPL-3.0-or-later**.
* Compiled binaries include open-source Rust dependencies licensed under compatible terms (MIT, Apache-2.0, BSD, BSL-1.0, Zlib, MPL-2.0, and OFL-1.1). See [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES.html) *(remove if you don't include a generated notice file)* for full attribution details.


