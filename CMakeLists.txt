# --- BXBE: the BoxBlade Engine ---
#
# The plan: B:\Game Development\Boxblade\Engine\Docs\BoxBlade_BXBE_Plan.md.
# Dependencies come from vcpkg (vcpkg.json), pinned by its builtin-baseline;
# the presets (CMakePresets.json) point CMake at VCPKG_ROOT's toolchain.
#
# The engine is a library (bxbe_engine); BoxBlade is the program built on it
# (bxbe), and the tests link the same library (plan §6).
cmake_minimum_required(VERSION 3.28)
project(BXBE LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SDL3 CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(Tracy CONFIG REQUIRED)
find_package(doctest CONFIG REQUIRED)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra)
endif()

# ImGui's Vulkan backend, compiled here rather than taken from vcpkg: vcpkg's
# calls vulkan-1 directly, and those names clash with volk's at link time.
# IMGUI_IMPL_VULKAN_USE_VOLK makes it call through volk. Keep the files at the
# same ImGui version as vcpkg's imgui (1.93.0 docking).
add_library(imgui_vulkan STATIC third_party/imgui/imgui_impl_vulkan.cpp)
target_include_directories(imgui_vulkan PUBLIC third_party/imgui)
target_compile_definitions(imgui_vulkan PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK)
target_link_libraries(imgui_vulkan PUBLIC imgui::imgui volk::volk)
if(MSVC)
  target_compile_options(imgui_vulkan PRIVATE /W0)
else()
  target_compile_options(imgui_vulkan PRIVATE -w)
endif()

add_library(bxbe_engine STATIC
  src/engine/log.cpp
  src/engine/caps.cpp
  src/engine/tier.cpp
  src/engine/store.cpp
  src/engine/gpu.cpp
  src/engine/swapchain.cpp
  src/engine/vma.cpp
  src/engine/cvar.cpp
  src/engine/console.cpp
  src/engine/module.cpp
  src/engine/devui.cpp)
target_include_directories(bxbe_engine PUBLIC src)
target_link_libraries(bxbe_engine PUBLIC SDL3::SDL3 volk::volk GPUOpen::VulkanMemoryAllocator imgui::imgui imgui_vulkan)
# VMA's implementation is third-party code; keep its warnings out of ours.
if(MSVC)
  set_source_files_properties(src/engine/vma.cpp PROPERTIES COMPILE_OPTIONS "/W0")
else()
  set_source_files_properties(src/engine/vma.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

add_executable(bxbe src/main.cpp)
target_link_libraries(bxbe PRIVATE bxbe_engine Tracy::TracyClient)

enable_testing()
add_executable(bxbe_tests tests/main.cpp tests/tier_tests.cpp tests/store_tests.cpp tests/console_tests.cpp)
target_link_libraries(bxbe_tests PRIVATE bxbe_engine doctest::doctest)
add_test(NAME bxbe_tests COMMAND bxbe_tests)
