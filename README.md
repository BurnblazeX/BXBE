# BXBE — the BoxBlade Engine

A native engine for Project BoxBlade: C++20, Vulkan, Slang, SDL3. It replaces WebBXB, the JS/WebGPU engine in [WebBXB](https://github.com/BurnblazeX/WebBXB).

The engine is a static library (`bxbe_engine`), the game is the program built on it (`bxbe`), and the tests (`bxbe_tests`) link the same library. Shaders are compiled from Slang to SPIR-V at build time, and the build copies the shaders, `levels/` and `assets/` next to the program.

| Platform | Preset | How | Output |
| --- | --- | --- | --- |
| Windows x64 | `windows` | `cmake --preset windows` | `build/windows/<Debug\|Release>/bxbe.exe` |
| Linux x86_64 (.deb) | `linux` | `tools/linux/build_deb.sh` | `build/deb/boxblade_<version>_amd64.deb` |
| Linux x86_64 (direct) | `linux` | `cmake --preset linux` | `build/linux/Release/bxbe` |
| Android arm64 | `android` | `python tools/android/build_apk.py` | `build/android/BoxBlade-<version>.apk` |

macOS and iOS are not supported: there are no presets for them.

The game needs a GPU with **Vulkan 1.1** or newer. Tier A (ray queries) needs a GPU with hardware ray tracing; the other tiers run without it.


## Dependencies

### Tools

| Tool | Version | Used for |
| --- | --- | --- |
| CMake | 3.28 or newer (presets format 6) | every build |
| vcpkg | any recent clone, with `VCPKG_ROOT` set | the C++ libraries below |
| Slang compiler (`slangc`) | the one in the Vulkan SDK 1.4.x; the .deb build pins Slang 2026.17 | shaders |
| Ninja | any recent | Linux and Android builds (Visual Studio ships one) |
| Visual Studio 2026 (or Build Tools 2026) | with "Desktop development with C++" | Windows |
| Clang 20 with libc++ 20 | from apt.llvm.org | Linux |
| Android SDK: NDK, build-tools, platform, platform-tools | NDK r29, build-tools 36.1, API 28 or newer | Android |
| JDK | 17 or newer | Android (javac, keytool) |
| Python 3 | 3.9 or newer | the APK script, the picture check, perf and map tools |
| numpy, Pillow (pip) | any recent | `tools/shots.py` (the `shots` test) and `tools/map/*.py` |
| Node.js | any recent | only `tools/golden/make_golden.mjs` |

`slangc` is found on `PATH` or in `$VULKAN_SDK/Bin` (`bin` on Linux).

### Libraries (vcpkg)

`vcpkg.json` lists them and its `builtin-baseline` pins their versions, so the first configure downloads and builds them; nothing to install by hand. At the current baseline:

| Library | Version | Features |
| --- | --- | --- |
| SDL3 | 3.4.20 | `vulkan` |
| volk | 1.4.363.0 | |
| Vulkan headers | 1.4.363.0 | |
| Vulkan Memory Allocator | 3.5.0 | |
| Dear ImGui | 1.93.0 (docking) | `docking-experimental`, `sdl3-binding` |
| Tracy | 0.15.0 | `on-demand`; `cli-tools` on Windows (`tracy-capture`) |
| doctest | 2.5.3 | |
| stb | 2026-08-02 | |
| libdeflate | 1.26 | |

In `third_party/`: ImGui's Vulkan backend (built here against volk, kept at the same version as vcpkg's ImGui) and RenderDoc's `renderdoc_app.h`.

### Installing vcpkg

```
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat -disableMetrics
setx VCPKG_ROOT C:\vcpkg
```

On Linux: `git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh -disableMetrics`, then `export VCPKG_ROOT=~/vcpkg`. Open a new terminal after `setx` so the variable is seen.


## Windows

1. Install [Visual Studio 2026](https://visualstudio.microsoft.com/) (Community is fine, or the Build Tools) with the **Desktop development with C++** workload. It brings MSVC, CMake and Ninja.
2. Install [CMake](https://cmake.org/download/) 3.28 or newer if you want it outside Visual Studio's prompt.
3. Install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) 1.4.x. The installer sets `VULKAN_SDK`; `slangc.exe` is in its `Bin` folder.
4. Install vcpkg and set `VCPKG_ROOT` (above).
5. Build and test, from a terminal in the repository:

```
cmake --preset windows
cmake --build --preset debug
ctest --preset debug
```

`cmake --build --preset release` builds Release. The program is `build\windows\Debug\bxbe.exe` (or `Release\`), with `bxbe-ctl.exe` and `bxbe_tests.exe` beside it. The first configure builds the dependencies through vcpkg and takes a few minutes.

`ctest --preset debug -LE gpu` leaves out the picture check (`shots`), which needs a GPU and Python with numpy and Pillow (`pip install numpy pillow`).

Notes:
- Shader compiles run at most 6 at once (`-DBXBE_SLANG_JOBS=<n>` changes it); each takes up to half a GB. A cold build of everything needs plenty of commit memory: with a small fixed page file the Debug build can abort, so let Windows manage the page file or raise it.
- If the game is running, the Debug link fails with LNK1168 (`bxbe.exe` is locked). Close it or build Release.
- `-DBXBE_DEV=OFF` makes a player build: no shader hot reload, control channel or dev defaults. Dev builds (the default) read shaders, levels and art from the source folders.


## Linux

### The .deb (Debian, Ubuntu, ChromeOS, WSL)

`tools/linux/build_deb.sh` builds BoxBlade in a Debian 12 (bookworm) chroot, the same system as ChromeOS's Linux container, so the package runs there and on anything newer. It runs as root on any Debian or Ubuntu, or in WSL on Windows:

```
wsl -d Debian -u root -- sh tools/linux/build_deb.sh
```

(from Git Bash, put `MSYS_NO_PATHCONV=1` in front), or on Linux:

```
sudo sh tools/linux/build_deb.sh
```

The first run makes the chroot at `/srv/bookworm` with debootstrap and installs everything into it: Clang 20 and libc++ from apt.llvm.org, SDL's X11, Wayland, audio and input headers, CMake and Ninja from pip, vcpkg and Slang 2026.17. Later runs reuse it. Each run copies the working tree in, configures with `BXBE_DEV=OFF`, builds, runs the tests and packs `build/deb/boxblade_<version>_amd64.deb`.

Install it with `sudo apt install ./build/deb/boxblade_*_amd64.deb`. The game goes in `/opt/boxblade`, with the `boxblade` launcher in `/usr/bin` and a desktop entry. It needs `libvulkan1` and a Vulkan driver (`mesa-vulkan-drivers` is recommended).

### A direct build

The `linux` preset builds with Clang 20 and libc++ (`tools/linux/clang-libcxx.cmake`, triplet `x64-linux-libcxx`), because Debian 12's GCC 12 has no `<format>`. On Debian 12 or newer, or Ubuntu 22.04 or newer:

```
# Clang 20 and libc++ (https://apt.llvm.org)
wget https://apt.llvm.org/llvm.sh && sudo bash llvm.sh 20
sudo apt install libc++-20-dev libc++abi-20-dev

# Build tools, and the headers SDL3 builds against
sudo apt install build-essential git curl zip unzip tar pkg-config ninja-build python3 python3-venv \
  autoconf automake autoconf-archive libtool libltdl-dev bison flex \
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev libxi-dev libxss-dev libxtst-dev \
  libxkbcommon-dev libwayland-dev wayland-protocols libdecor-0-dev libegl1-mesa-dev libgl-dev \
  libdbus-1-dev libibus-1.0-dev libudev-dev libasound2-dev libpulse-dev libdrm-dev libgbm-dev \
  libvulkan1 mesa-vulkan-drivers
```

Then CMake 3.28 or newer (the distribution's if it's new enough, else `pip install cmake`), vcpkg with `VCPKG_ROOT` set, and `slangc` on `PATH`, from the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#linux) or a [Slang release](https://github.com/shader-slang/slang/releases) (`slang-<version>-linux-x86_64.tar.gz`, its `bin/`). Then:

```
cmake --preset linux
cmake --build --preset linux
./build/linux/Release/bxbe_tests
./build/linux/Release/bxbe
```

`cd build/linux && cpack -G DEB` packs a .deb from this build, though it only runs on systems at least as new as the one that built it.


## Android

`tools/android/build_apk.py` builds an arm64 APK without Gradle: the `android` preset builds `libmain.so` and the shaders through vcpkg and the NDK, then the SDK's own tools compile SDL's Java glue (taken from the SDL source vcpkg downloaded, the same version) and `BXBEActivity`, pack the shaders, levels and art as APK assets, and align and sign the APK with a debug key.

1. Install the Android SDK, with [Android Studio](https://developer.android.com/studio) or the [command-line tools](https://developer.android.com/studio#command-line-tools-only). With `sdkmanager`, install:
   ```
   sdkmanager --no-metrics "ndk;<29.x>" "build-tools;36.1.0" "platforms;android-36" "platform-tools"
   ```
   (`sdkmanager --list` shows the exact NDK r29 version string. The script picks the newest NDK and build-tools installed, and the newest platform as the target SDK; the minimum is API 28.)
2. Install a JDK 17 or newer, e.g. [Temurin](https://adoptium.net/).
3. Set the environment, or rely on the script's defaults:
   - `ANDROID_HOME`: the SDK (default `B:/Programs/Android/Sdk`)
   - `ANDROID_NDK_HOME`: the NDK (default: the newest under `$ANDROID_HOME/ndk`)
   - `JAVA_HOME`: the JDK (default: the newest `C:/Program Files/Java/jdk-*`)
   - `VCPKG_ROOT`: vcpkg (default `C:/vcpkg`)
4. Have Ninja on `PATH` (on Windows the script falls back to Visual Studio's) and `slangc` from the Vulkan SDK, as for Windows.
5. Build:

```
python tools/android/build_apk.py
```

The APK is `build/android/BoxBlade-<version>.apk` (e.g. `BoxBlade-A03-00a.apk`).

| Flag | Does |
| --- | --- |
| `--install` | installs it on a phone over USB (`adb`, with USB debugging on) |
| `--skip-native` | only repacks; `libmain.so` is already built |
| `--release` | `BXBE_DEV=OFF`, for an APK that leaves the dev phones |

The debug key is made the first time as `bxbe-debug.keystore`, in the folder that holds the SDK (outside the repository). The phone needs Vulkan 1.1. Its log: `adb logcat -s BXBE`.

The tests don't build for Android; they run on the PC.


## Tests

- `ctest --preset debug` (Windows) runs the unit tests (`bxbe_tests`, doctest) and the picture check (`shots`); `-LE gpu` leaves the picture check out. On Linux run `build/linux/Release/bxbe_tests`.
- `python tools/shots.py [--exe <bxbe>] [--tiers c,b,a] [--update]` runs the picture check by hand: headless shots of fixed views, each tier, against `tests/shots/`.
- `python tools/scale_test.py [--exe <bxbe>]` runs the world-scale test.
- `node tools/golden/make_golden.mjs <path to WebBXB>` regenerates `tests/golden/` from WebBXB's own code; run it when WebBXB changes.

Pass `--store <scratch folder>` to any test run of `bxbe` so it doesn't touch your saved tier, config or pipeline cache.


## Other tools

- `bxbe-ctl [--port N] [--json] "<line>"` drives a running dev build over its control channel (127.0.0.1:27350).
- `python tools/gpu_spikes.py <file.tracy>` summarises a Tracy capture made with the `trace` console command (dev builds on Windows).
- `tools/map/erode` is a separate CMake project (the terrain erosion tool): `cmake -S tools/map/erode -B build/erode && cmake --build build/erode --config Release`.
