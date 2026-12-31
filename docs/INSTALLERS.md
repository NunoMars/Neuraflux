# Neuraflux desktop installers

## Windows x64: one setup, private runtime

Windows Setup is a small online installer. It distributes Neuraflux's own
source, graphical launcher, uninstall tool and license notices, **not** Microsoft
runtime DLLs. With your consent when starting Setup, it downloads about 51 MB:
the full official CPython 3.15.3 x64 runtime ZIP (with Tk), directly from
python.org, the official NumPy 2.6.0 CPython x64 wheel, and redis-py 8.2.1 directly from PyPI. Redis is an optional cache client, not a local server.
All archives are pinned by SHA-256 and exact byte length. Setup extracts them
into Neuraflux's own directory, verifies the real native desktop UI including
its logo before completing, and never invokes the global Python installer.
This means no separate Python install, registry-based Python registration,
administrator permission or global PATH changes. Internet is required **once**
for installation; local inference subsequently uses no cloud service.

1. Download the Windows x64 Setup.exe release artifact and SHA-256 file.
2. Check the SHA-256 (PowerShell: `Get-FileHash .\Neuraflux-*-Setup.exe -Algorithm SHA256`).
3. Double-click Setup and accept the one-time downloads. The app is installed
   under `%LOCALAPPDATA%\Programs\Neuraflux-VERSION`, with desktop and Start menu
   shortcuts, and a per-user Installed Apps entry.
4. Launch Neuraflux from its new icon.

Uninstall using Windows Installed Apps or the installed `Uninstall.exe`. Close
the UI before uninstalling. Setup never merges into an existing installation
directory. Each release has its own directory; remove old versions when no
longer needed. Uninstaller removes the files listed by its installation manifest
and leaves unknown files alone. If a running/locked file prevents uninstall, close the application and retry; the retry entry point and manifest are retained. For recovery from a partial removal, run the original Setup with `--uninstall-directory "<installation directory>"`. Keep GGUF models and conversation exports
outside the installation directory. The binary is unsigned; SmartScreen may
display a reputation warning. Verify its origin and checksum independently;
do not disable operating-system protection.

NVIDIA CUDA/NVRTC remains optional and may need a compatible installed driver
and SDK. No model is downloaded automatically. The application admits supported
local GGUF architectures; support is not universal.

## Linux (x86_64)

The Linux artifacts target Ubuntu 24.04 x86_64. This is a package for an ordinary
desktop environment, not a headless server. It bundles Python 3.15.3, NumPy and redis-py,
not the system graphics, Tcl/Tk native libraries or C runtime. CUDA is not
qualified on Linux. No model is included.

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
  files during removal. Menu-entry collisions or copy errors roll back the owned files; a different XDG_DATA_HOME during uninstall does not remove another entry. If removal is interrupted, recover with the original unpacked bundle: `uninstall-neuraflux.sh --directory "<installation directory>"`.

Linux package availability requires a passing Ubuntu package-build and
installed-app smoke test. Other Linux distributions, ARM and GPU Linux support
are not claimed.

## Build from source

No model or credentials are packaged. Windows x64 uses the free .NET Framework
C# compiler included with Windows; Setup itself contains no Python/NumPy runtime
or proprietary DLLs:

```powershell
python scripts/packaging/build_desktop_packages.py --output dist/desktop
```

Ubuntu 24.04 x86_64 (use standard GIL-enabled Python 3.15.3, Tk and Xvfb on CI):

```sh
python -m pip install --require-hashes --no-deps -r scripts/packaging/linux-requirements.txt
xvfb-run -a python scripts/packaging/build_desktop_packages.py --output dist/desktop
```

If NumPy and redis-py are installed into another local Python 3.15.3 environment, pass
`--numpy-python <path-to-python>`. The packaged Linux native dependencies are
resolved to actually installed Ubuntu packages before creation of the Debian
metadata. Verify package behavior in the supported image before putting it
on a public release.

## Dependency and license provenance

`scripts/packaging/licenses/PROVENANCE.json` pins official source commits,
runtime archive URLs, sizes and SHA-256s. Setup retains the official Python and
wheel contents at the destination, including upstream notices. The source
license and third-party acknowledgments for CPython 3.15.3, original Tcl/Tk
9.0.5 notices, and the exact OpenSSL 3.5.10 license are independently included
in the setup and Linux packages. Linux builds verify those notice hashes and
copy the NumPy wheel's unmodified license directory (including OpenBLAS, LAPACK
and GCC runtime exception notices) and preserve any installed Tcl/Tk notices
when including script libraries. Native libraries supplied by Ubuntu remain
managed by Ubuntu.

PyPI upstream source: https://pypi.org/project/numpy/2.6.0/#files
Redis client source: https://pypi.org/project/redis/8.2.1/#files (MIT license included).
CPython upstream source: https://github.com/python/cpython/tree/v3.15.3
OpenBLAS source: https://github.com/OpenMathLib/OpenBLAS/
GCC runtime source and exception: https://gcc.gnu.org/git/ and
https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html
Microsoft runtime redistribution terms:
https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files

The Windows design avoids distributing Microsoft runtime files from a developer's
local Python/NumPy installations. Any former offline bundle is internal-only
and should not be published without verified redistribution rights.

Branding assets: original vector icon `backend/inference_engine/gui/neuraflux-logo.svg`,
wordmark `neuraflux-wordmark.svg`, transparent 512-pixel PNG and multi-resolution
Windows ICO. Reproduce raster assets with `python scripts/packaging/render_brand.py`
using NumPy.
