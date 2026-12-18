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
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)  # no C++ modules; Ninja would scan every source for them
# Single-config generators (Ninja on Linux): the program in <build>/<config>/, beside
# the shaders, levels and art it reads (multi-config Visual Studio does this itself).
if(NOT ANDROID AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>")
endif()

find_package(SDL3 CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(Tracy CONFIG REQUIRED)
find_package(doctest CONFIG REQUIRED)
find_package(Stb REQUIRED)
find_package(libdeflate CONFIG REQUIRED)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  # -Wno-missing-field-initializers: Vulkan structs start as {VK_STRUCTURE_TYPE_...}, the rest zero on purpose.
  add_compile_options(-Wall -Wextra -Wno-missing-field-initializers)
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
  src/engine/jobs.cpp
  src/engine/caps.cpp
  src/engine/tier.cpp
  src/engine/store.cpp
  src/engine/gpu.cpp
  src/engine/render_cvars.cpp
  src/engine/swapchain.cpp
  src/engine/vma.cpp
  src/engine/cvar.cpp
  src/engine/console.cpp
  src/engine/module.cpp
  src/engine/devui.cpp
  src/engine/perf.cpp
  src/engine/perfhint.cpp
  src/engine/shaders.cpp
  src/engine/pipecache.cpp
  src/engine/framegraph.cpp
  src/engine/renderer.cpp
  src/engine/rendertarget.cpp
  src/engine/offscreen.cpp
  src/engine/async_queue.cpp
  src/engine/net.cpp
  src/engine/control.cpp
  src/engine/renderdoc.cpp
  src/engine/stb.cpp
  src/engine/world/materials.cpp
  src/engine/world/particles.cpp
  src/engine/world/block.cpp
  src/engine/world/scale.cpp
  src/engine/world/chunks.cpp
  src/engine/world/zone.cpp
  src/engine/world/exits.cpp
  src/engine/world/world.cpp
  src/engine/world/ground.cpp
  src/engine/world/smoke.cpp
  src/engine/world/lights.cpp
  src/engine/world/interact.cpp
  src/engine/world/model.cpp
  src/engine/world/rig.cpp
  src/engine/world/gait.cpp
  src/engine/world/trees.cpp
  src/engine/world/interior.cpp
  src/engine/world/path.cpp
  src/engine/world/movement.cpp
  src/engine/world/gridwalk.cpp
  src/engine/world/orders.cpp
  src/engine/sim/clock.cpp
  src/engine/sim/rng.cpp
  src/engine/world/faces.cpp
  src/engine/render/camera.cpp
  src/engine/render/terrain_mesh.cpp
  src/engine/render/set_copies.cpp
  src/engine/render/field_lights.cpp
  src/engine/render/world_mesh.cpp
  src/engine/render/terrain.cpp
  src/engine/render/light_volume.cpp
  src/engine/render/room_meter.cpp
  src/engine/render/world_leaves.cpp
  src/engine/render/world_models.cpp
  src/engine/render/world_smoke.cpp
  src/engine/render/world_particles.cpp
  src/engine/render/world_rigs.cpp
  src/engine/render/mirror_light.cpp
  src/engine/render/rigs.cpp
  src/engine/render/mirrors.cpp
  src/engine/render/lift_mask.cpp
  src/engine/render/texel_cache.cpp
  src/engine/render/sun_map.cpp
  src/engine/render/world_sky.cpp
  src/engine/render/atmosphere.cpp
  src/engine/render/skylight.cpp
  src/engine/render/boxlight.cpp
  src/engine/render/flood.cpp
  src/engine/render/world_flood.cpp
  src/engine/render/field.cpp
  src/engine/render/field_band.cpp
  src/engine/render/field_pass.cpp
  src/engine/render/rt_scene.cpp
  src/engine/render/rt_pass.cpp
  src/engine/render/textures.cpp
  src/engine/render/icons.cpp
  src/engine/models.cpp
  src/engine/tools/editor.cpp
  src/engine/tools/light_tool.cpp
  src/engine/tools/overlay.cpp
  src/engine/tools/debug_views.cpp
  src/engine/tools/editor_panel.cpp
  src/engine/tools/panel.cpp
  src/engine/tools/panel_icons.cpp
  src/engine/render/sprites.cpp
  src/engine/render/image_array.cpp
  src/engine/world/character.cpp
  src/engine/world/edit.cpp
  src/engine/world/world_commands.cpp)
target_include_directories(bxbe_engine PUBLIC src)
target_include_directories(bxbe_engine PRIVATE ${Stb_INCLUDE_DIR} third_party/renderdoc)
target_link_libraries(bxbe_engine PUBLIC SDL3::SDL3 volk::volk GPUOpen::VulkanMemoryAllocator imgui::imgui imgui_vulkan
                                         Tracy::TracyClient
                                         $<IF:$<TARGET_EXISTS:libdeflate::libdeflate_shared>,libdeflate::libdeflate_shared,libdeflate::libdeflate_static>)
if(WIN32)
  target_link_libraries(bxbe_engine PUBLIC ws2_32)
endif()
if(ANDROID)
  target_link_libraries(bxbe_engine PUBLIC log android)  # logcat
endif()
# VMA's and stb's implementations are third-party code; keep their warnings out of ours.
if(MSVC)
  set_source_files_properties(src/engine/vma.cpp src/engine/stb.cpp PROPERTIES COMPILE_OPTIONS "/W0")
else()
  set_source_files_properties(src/engine/vma.cpp src/engine/stb.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

# On Android the program is libmain.so, which SDL's Java activity loads and
# calls into (tools/android/build_apk.py packs it with the shaders, levels and art).
# The game (src/game/) builds into the program, on the engine library.
set(BXBE_GAME_SOURCES
  src/game/game.cpp
  src/game/art.cpp
  src/game/body.cpp
  src/game/effects.cpp
  src/game/npcs.cpp
  src/game/player.cpp
  src/game/rules.cpp
  src/game/sheets.cpp
  src/game/sheet_window.cpp
  src/game/character_screen.cpp
  src/game/debug_panel.cpp
  src/game/spells.cpp
  src/game/torches.cpp
  src/game/interactions.cpp
  src/game/interior_lift.cpp)
if(ANDROID)
  add_library(bxbe SHARED src/main.cpp ${BXBE_GAME_SOURCES})
  set_target_properties(bxbe PROPERTIES OUTPUT_NAME main)
else()
  add_executable(bxbe src/main.cpp ${BXBE_GAME_SOURCES})
endif()
target_link_libraries(bxbe PRIVATE bxbe_engine)

# bxbe-ctl: the control channel's command-line client.
if(NOT ANDROID)
  add_executable(bxbe-ctl tools/bxbe_ctl.cpp)
  target_link_libraries(bxbe-ctl PRIVATE bxbe_engine)
endif()

# --- Shaders: Slang to SPIR-V at build time (plan §9) ---
#
# shaders/shaders.list names each entry; every one becomes <name>.spv in
# shaders/ next to the program, with the list copied beside them. Each is
# rebuilt when its source or a file it includes changes (slangc's depfile).
# At most kSlangJobs compile at once: each takes up to half a GB, and all of
# them at once (a common file changed) ran a 32-thread machine out of memory,
# slangc failing to load spirv-opt or crashing. The flags must match
# slangcArgs() in src/engine/shaders.cpp, which hot reload uses.
find_program(SLANGC slangc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)
set(BXBE_SLANG_JOBS 6 CACHE STRING "Shader compiles at once")
set_property(GLOBAL APPEND PROPERTY JOB_POOLS slangc=${BXBE_SLANG_JOBS})  # Ninja
file(WRITE "${CMAKE_BINARY_DIR}/slangc.props"  # Visual Studio: MSBuild's parallel custom build steps
  "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
  "<Project xmlns=\"http://schemas.microsoft.com/developer/msbuild/2003\">\n"
  "  <ItemDefinitionGroup><CustomBuild><MaxProcesses>${BXBE_SLANG_JOBS}</MaxProcesses></CustomBuild></ItemDefinitionGroup>\n"
  "</Project>\n")
option(BXBE_DEV "A dev build: shader hot reload, and the control channel on by default" ON)

set(SHADER_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(SHADER_OUT "${CMAKE_BINARY_DIR}/$<CONFIG>/shaders")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SHADER_DIR}/shaders.list")
file(STRINGS "${SHADER_DIR}/shaders.list" SHADER_LINES)
set(SHADER_OUTPUTS "${SHADER_OUT}/shaders.list")
add_custom_command(OUTPUT "${SHADER_OUT}/shaders.list"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_OUT}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SHADER_DIR}/shaders.list" "${SHADER_OUT}/shaders.list"
  DEPENDS "${SHADER_DIR}/shaders.list" VERBATIM)
foreach(line IN LISTS SHADER_LINES)
  string(STRIP "${line}" line)
  if(line STREQUAL "" OR line MATCHES "^#")
    continue()
  endif()
  string(REGEX REPLACE "[ \t]+" ";" fields "${line}")
  list(GET fields 0 name)
  list(GET fields 1 source)
  list(GET fields 2 entry)
  list(GET fields 3 stage)
  list(LENGTH fields field_count)
  set(variant "")
  if(field_count GREATER 4)
    list(GET fields 4 variant)
  endif()
  add_custom_command(OUTPUT "${SHADER_OUT}/${name}.spv"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_OUT}"
    COMMAND "${SLANGC}" "${SHADER_DIR}/${source}" -target spirv -profile spirv_1_3 -entry ${entry} -stage ${stage}
            -I "${SHADER_DIR}" -o "${SHADER_OUT}/${name}.spv" -depfile "${SHADER_OUT}/${name}.d"
    DEPENDS "${SHADER_DIR}/${source}"
    DEPFILE "${SHADER_OUT}/${name}.d"
    JOB_POOL slangc
    COMMENT "slangc ${name}"
    VERBATIM)
  list(APPEND SHADER_OUTPUTS "${SHADER_OUT}/${name}.spv")
  # `a`: the Tier A twin, SPIR-V 1.4 with ray queries (src/engine/shaders.h).
  if(variant STREQUAL "a")
    add_custom_command(OUTPUT "${SHADER_OUT}/${name}.a.spv"
      COMMAND "${SLANGC}" "${SHADER_DIR}/${source}" -target spirv -profile spirv_1_4 -entry ${entry} -stage ${stage}
              -I "${SHADER_DIR}" -o "${SHADER_OUT}/${name}.a.spv" -capability spvRayQueryKHR -DTIER_A=1
              -depfile "${SHADER_OUT}/${name}.a.d"
      DEPENDS "${SHADER_DIR}/${source}" "${SHADER_OUT}/${name}.spv"
      DEPFILE "${SHADER_OUT}/${name}.a.d"
      JOB_POOL slangc
      COMMENT "slangc ${name}.a"
      VERBATIM)
    list(APPEND SHADER_OUTPUTS "${SHADER_OUT}/${name}.a.spv")
  endif()
endforeach()
add_custom_target(bxbe_shaders DEPENDS ${SHADER_OUTPUTS})
set_target_properties(bxbe_shaders PROPERTIES VS_USER_PROPS "${CMAKE_BINARY_DIR}/slangc.props")
add_dependencies(bxbe bxbe_shaders)

# --- Levels: levels/*.bxz next to the program (`load <zone>` looks there) ---
#
# levels/ holds the zones, built in BXBE's editor (first copied from WebBXB);
# dev builds save to it, other builds to the store's levels folder.
file(GLOB LEVEL_FILES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/levels/*.bxz")
set(LEVEL_OUTPUTS)
foreach(level IN LISTS LEVEL_FILES)
  get_filename_component(level_name "${level}" NAME)
  add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/$<CONFIG>/levels/${level_name}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/$<CONFIG>/levels"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${level}" "${CMAKE_BINARY_DIR}/$<CONFIG>/levels/${level_name}"
    DEPENDS "${level}" VERBATIM)
  list(APPEND LEVEL_OUTPUTS "${CMAKE_BINARY_DIR}/$<CONFIG>/levels/${level_name}")
endforeach()
add_custom_target(bxbe_levels DEPENDS ${LEVEL_OUTPUTS})
add_dependencies(bxbe bxbe_levels)

# --- Assets: assets/ (the user's art) next to the program; dev builds read the
# source folder instead, so a saved texture shows without a build.
add_custom_target(bxbe_assets
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_SOURCE_DIR}/assets"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/assets" "${CMAKE_BINARY_DIR}/$<CONFIG>/assets"
  VERBATIM)
add_dependencies(bxbe bxbe_assets)
if(BXBE_DEV)
  target_compile_definitions(bxbe PRIVATE BXBE_DEV BXBE_SHADER_SOURCE_DIR="${SHADER_DIR}" BXBE_SLANGC="${SLANGC}"
                                           BXBE_ASSETS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/assets"
                                           BXBE_LEVELS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/levels")
  # Tracy's capture tool, from vcpkg's tracy[cli-tools]: `trace` runs it.
  find_program(TRACY_CAPTURE tracy-capture HINTS "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/tools/tracy" NO_DEFAULT_PATH)
  if(TRACY_CAPTURE)
    target_compile_definitions(bxbe PRIVATE BXBE_TRACY_CAPTURE="${TRACY_CAPTURE}")
  else()
    message(STATUS "tracy-capture not found: `trace` will be unavailable")
  endif()
endif()

if(ANDROID)
  return()  # the tests run on the PC
endif()
enable_testing()
add_executable(bxbe_tests tests/main.cpp tests/tier_tests.cpp tests/store_tests.cpp tests/console_tests.cpp
                          tests/render_tests.cpp tests/control_tests.cpp tests/zone_tests.cpp tests/block_tests.cpp
                          tests/world_tests.cpp tests/ground_tests.cpp
                          tests/clock_tests.cpp tests/rng_tests.cpp tests/movement_tests.cpp
                          tests/terrain_tests.cpp tests/boxlight_tests.cpp tests/art_tests.cpp
                          tests/perf_tests.cpp tests/smoke_tests.cpp tests/model_tests.cpp
                          tests/interior_tests.cpp tests/edit_tests.cpp tests/icon_tests.cpp
                          tests/tree_tests.cpp tests/field_tests.cpp tests/sky_tests.cpp tests/rig_tests.cpp tests/gait_tests.cpp tests/mirror_tests.cpp
                          tests/rt_tests.cpp tests/job_tests.cpp tests/flood_tests.cpp
                          tests/rules_tests.cpp tests/material_tests.cpp tests/particle_tests.cpp src/game/rules.cpp)
target_link_libraries(bxbe_tests PRIVATE bxbe_engine doctest::doctest)
target_compile_definitions(bxbe_tests PRIVATE BXBE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME bxbe_tests COMMAND bxbe_tests)
# The picture check (tools/shots.py): headless shots of fixed views, each tier
# and turn, against tests/shots/ (needs the GPU; `ctest -LE gpu` leaves it out).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME shots COMMAND Python3::Interpreter "${CMAKE_SOURCE_DIR}/tools/shots.py" --exe $<TARGET_FILE:bxbe>
                              --out "${CMAKE_BINARY_DIR}/shots")
  set_tests_properties(shots PROPERTIES LABELS gpu TIMEOUT 1800)
  # BXSS at half the size against native (tools/bxss_test.py).
  add_test(NAME bxss COMMAND Python3::Interpreter "${CMAKE_SOURCE_DIR}/tools/bxss_test.py" --exe $<TARGET_FILE:bxbe>
                             --out "${CMAKE_BINARY_DIR}/bxss")
  set_tests_properties(bxss PROPERTIES LABELS gpu TIMEOUT 1800)
endif()

# --- Linux: a .deb (cpack -G DEB in the build folder; tools/linux/build_deb.sh) ---
#
# The game in /opt/boxblade with its shaders, levels and art beside it, a
# launcher in /usr/bin and a desktop entry (ChromeOS lists it in the launcher).
if(UNIX AND NOT APPLE)
  set(OUT "${CMAKE_BINARY_DIR}/$<CONFIG>")
  install(PROGRAMS "${OUT}/bxbe" "${OUT}/bxbe-ctl" DESTINATION opt/boxblade)
  install(DIRECTORY "${OUT}/shaders" "${OUT}/levels" "${OUT}/assets" DESTINATION opt/boxblade)
  install(PROGRAMS tools/linux/boxblade DESTINATION usr/bin)
  install(FILES tools/linux/boxblade.desktop DESTINATION usr/share/applications)
  # src/version.h's A01//06a as a Debian version: 0.01.06a.
  file(STRINGS src/version.h VERSION_LINE REGEX "VERSION = ")
  string(REGEX REPLACE ".*\"A([0-9]+)//([0-9]+)([a-z]?)\".*" "0.\\1.\\2\\3" BXBE_DEB_VERSION "${VERSION_LINE}")
  set(CPACK_GENERATOR DEB)
  set(CPACK_PACKAGE_NAME boxblade)
  set(CPACK_PACKAGE_VERSION "${BXBE_DEB_VERSION}")
  set(CPACK_PACKAGING_INSTALL_PREFIX /)  # the destinations are whole paths (opt/, usr/)
  set(CPACK_PACKAGE_CONTACT "BoxBlade")
  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "BoxBlade (the BXBE engine)")
  set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
  set(CPACK_DEBIAN_PACKAGE_SECTION games)
  set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
  # volk loads Vulkan at run time, so dpkg-shlibdeps can't see it.
  set(CPACK_DEBIAN_PACKAGE_DEPENDS "libvulkan1")
  set(CPACK_DEBIAN_PACKAGE_RECOMMENDS "mesa-vulkan-drivers")
  include(CPack)
endif()
