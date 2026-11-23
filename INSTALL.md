# Install

## 1. Python and packages

Tested on **Python 3.11** (Windows, Linux, macOS).

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

The `pip` path pulls `cadquery-ocp` (OpenCASCADE wheels) for STEP import.
If you prefer conda, `conda env create -f environment.yml` works equivalently.

## 2. CalculiX (`ccx`)

CalculiX is the FEM solver this app drives via subprocess. It is **not** a
Python package — install the binary separately.

### Windows

Download a pre-built distribution from [bConverged](https://www.bconverged.com/calculix/dnload.php) ("CalculiX for Windows", free).
Unpack, then either:

- Add the folder containing `ccx.exe` to your `PATH`, **or**
- Set the environment variable `CALCULIX_EXE` to the full path to `ccx.exe`.

Verify in a new terminal:

```bash
ccx -v
```

### Linux

```bash
sudo apt install calculix-ccx                # Debian / Ubuntu
sudo dnf install calculix                    # Fedora
```

### macOS (Homebrew)

```bash
brew install brewsci/science/calculix-ccx
```

## 3. Verify

```bash
python -m pytest tests/                      # 16 unit tests
python -m femas.app                          # launch the GUI
```

Then: File → Import STEP, Mesh → Generate, hover a face + press `p` to select,
Physics → Add Boundary Condition (and Assign Material), Solve → Run Linear Static.

If `ccx` is missing, the Solve action surfaces a clear error pointing back here.
