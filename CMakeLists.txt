# --- BXBE: the BoxBlade Engine ---
#
# The plan: B:\Game Development\Boxblade\Engine\Docs\BoxBlade_BXBE_Plan.md.
# Dependencies come from vcpkg (vcpkg.json), pinned by its builtin-baseline;
# the presets (CMakePresets.json) point CMake at VCPKG_ROOT's toolchain.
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

add_executable(bxbe src/main.cpp)
target_include_directories(bxbe PRIVATE src)
target_link_libraries(bxbe PRIVATE SDL3::SDL3 volk::volk GPUOpen::VulkanMemoryAllocator
                                   imgui::imgui Tracy::TracyClient)

enable_testing()
add_executable(bxbe_tests tests/main.cpp)
target_include_directories(bxbe_tests PRIVATE src)
target_link_libraries(bxbe_tests PRIVATE doctest::doctest)
add_test(NAME bxbe_tests COMMAND bxbe_tests)
