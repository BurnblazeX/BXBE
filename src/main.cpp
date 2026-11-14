// --- BXBE entry point (scaffold) ---
//
// Proves the toolchain and the vcpkg dependencies link: prints the version,
// SDL's version and the Vulkan loader's, then exits. B0 replaces it with the
// window, the device and the console (plan §10).
#include <cstdio>

#include <SDL3/SDL.h>
#include <volk.h>

#include "version.h"

int main(int, char**) {
  std::printf("BXBE %s\n", bxbe::VERSION);

  const int sdl = SDL_GetVersion();
  std::printf("SDL %d.%d.%d\n", SDL_VERSIONNUM_MAJOR(sdl), SDL_VERSIONNUM_MINOR(sdl), SDL_VERSIONNUM_MICRO(sdl));

  if (volkInitialize() != VK_SUCCESS) {
    std::printf("Vulkan: no loader found\n");
    return 1;
  }
  const uint32_t vk = volkGetInstanceVersion();
  std::printf("Vulkan loader %u.%u.%u\n", VK_API_VERSION_MAJOR(vk), VK_API_VERSION_MINOR(vk), VK_API_VERSION_PATCH(vk));
  return 0;
}
