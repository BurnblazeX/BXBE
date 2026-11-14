# BXBE — the BoxBlade Engine

A native engine for Project BoxBlade: C++20, Vulkan, Slang. It replaces WebBXB, the JS/WebGPU engine in [Project-BoxBlade](https://github.com/BurnblazeX/Project-BoxBlade).

The plan, decisions and phases are in `B:\Game Development\Boxblade\Engine\Docs\BoxBlade_BXBE_Plan.md`.

## Building (Windows)

Needs Visual Studio 2026 (or its Build Tools) with the C++ workload, CMake 3.28+, the Vulkan SDK, and vcpkg with `VCPKG_ROOT` set.

```
cmake --preset windows
cmake --build --preset debug
ctest --preset debug
```

The first configure builds the dependencies through vcpkg and takes a few minutes.
