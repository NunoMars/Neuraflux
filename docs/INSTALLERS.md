# Neuraflux desktop installers

The Windows x64 setup bundles CPython 3.15.3, Tk and NumPy 2.6.0 with the
Neuraflux engine and its desktop UI. No external Python installation, administrator
permission, global PATH modification, automatic model download or cloud inference
is required. NVIDIA CUDA/NVRTC remains optional and may need a compatible installed
driver and SDK. The desktop UI selects a compatible local GGUF; support is not
universal.

## Windows

1. Download the Windows x64 Setup.exe release artifact and its SHA-256 file.
2. Check the SHA-256 (PowerShell: `Get-FileHash .\Neuraflux-*-Setup.exe -Algorithm SHA256`).
3. Double-click the installer. It installs this version under
   `%LOCALAPPDATA%\Programs\Neuraflux-VERSION` and creates Start menu and desktop
   shortcuts, as well as a per-user Installed Apps entry.
4. Launch Neuraflux from its new icon.

Uninstall using Windows Installed Apps or the installed `Uninstall.exe`. Close
the UI before uninstalling. Setup never merges into an existing installation
directory. Each release has its own directory; remove old versions when no
longer needed. Uninstaller removes the files listed by its installation manifest
and leaves unknown files alone. Keep GGUF models and conversation exports
outside the installation directory. The binary is unsigned; SmartScreen may
display a reputation warning. Verify its origin and checksum independently;
do not disable operating-system protection.

## Linux (x86_64)

The Linux artifacts target Ubuntu 24.04 x86_64. This is a package for an ordinary
desktop environment, not a headless server. It bundles Python 3.15.3 and NumPy,
not the system graphics, Tcl/Tk or C runtime libraries. CUDA is not qualified
on Linux. No model is included.

* **.deb:** open the downloaded package in Ubuntu's package installer and install
  it. The system package manager handles native dependencies and may ask for
  administrator authentication. Launch Neuraflux from the app menu. Remove it
  with the same package manager. Each version has a distinct package name.
* **Portable .tar.gz:** extract it and execute `install-neuraflux.sh` (permission
  and desktop execution policy may require opening a terminal). The graphical
  setup installs into `~/.local/opt/neuraflux-VERSION` and adds an application-menu
  entry. No administrator access needed, assuming system GUI libraries are
  already present. Launch without installing by running `neuraflux-launch`.
  Run the installed copy of `uninstall-neuraflux.sh` to remove it. The private
  install refuses to overwrite an existing destination and preserves unknown
  files during removal.

Linux package availability requires a passing Ubuntu package-build and
installed-app smoke test. Other Linux distributions, ARM and GPU Linux support
are not claimed.

## Build from source

The build uses only an already installed, **standard GIL-enabled** CPython 3.15.3
and NumPy 2.6.0. No external model or credentials are packaged. It checks version,
architecture and the license files, copies the installed runtime and engine,
excludes tests, user configs and model weights, and generates a SHA-256 sidecar.

Windows x64: the free .NET Framework 4 C# compiler included with Windows builds
a graphical self-extracting installer and application launcher.

```powershell
python scripts/packaging/build_desktop_packages.py --output dist/desktop
```

If NumPy is installed in another local Python 3.15.3 environment, pass
`--numpy-python <path-to-python>`.

Ubuntu 24.04 x86_64 desktop or CI (Tk required, Xvfb for headless build):

```sh
xvfb-run -a python scripts/packaging/build_desktop_packages.py --output dist/desktop
```

The Linux builder checks native dynamic dependencies against Ubuntu's package
database and creates both a portable tar archive and a Debian-format package
with those dependency names. Verify package behavior in the supported image
before putting it on a public release.

Branding assets: original vector icon `backend/inference_engine/gui/neuraflux-logo.svg`,
wordmark `neuraflux-wordmark.svg`, transparent 512-pixel PNG and multi-resolution
Windows ICO. Reproduce the raster assets with
`python scripts/packaging/render_brand.py` using NumPy.
