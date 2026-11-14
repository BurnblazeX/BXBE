#include "engine/renderdoc.h"

#include <renderdoc_app.h>

#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "engine/log.h"

namespace bxbe {

struct RenderDoc::Api : RENDERDOC_API_1_6_0 {};

namespace {

#ifdef _WIN32
// RenderDoc registers its Vulkan layer as an implicit layer: the manifest's
// folder holds renderdoc.dll.
std::filesystem::path findLibrary() {
  for (HKEY root : {HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER}) {
    HKEY key = nullptr;
    if (RegOpenKeyExW(root, L"SOFTWARE\\Khronos\\Vulkan\\ImplicitLayers", 0, KEY_READ, &key) != ERROR_SUCCESS) continue;
    for (DWORD i = 0;; ++i) {
      wchar_t name[1024];
      DWORD length = 1024;
      if (RegEnumValueW(key, i, name, &length, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
      const std::filesystem::path manifest(std::wstring(name, length));
      if (manifest.filename() == L"renderdoc.json") {
        RegCloseKey(key);
        return manifest.parent_path() / L"renderdoc.dll";
      }
    }
    RegCloseKey(key);
  }
  return {};
}

void* openLibrary(bool wanted) {
  if (HMODULE m = GetModuleHandleW(L"renderdoc.dll")) return m;  // launched from RenderDoc
  if (!wanted) return nullptr;
  const std::filesystem::path dll = findLibrary();
  if (dll.empty()) return nullptr;
  return LoadLibraryW(dll.c_str());
}

void* symbol(void* library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
}

void setEnv(const char* name, const char* value) { _putenv_s(name, value); }
#else
void* openLibrary(bool wanted) {
  if (void* m = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD)) return m;
  return wanted ? dlopen("librenderdoc.so", RTLD_NOW) : nullptr;
}

void* symbol(void* library, const char* name) { return dlsym(library, name); }

void setEnv(const char* name, const char* value) { setenv(name, value, 1); }
#endif

}  // namespace

bool RenderDoc::load(bool wanted) {
  // Its layer stays dormant unless this is set before the instance exists.
  if (wanted) setEnv("ENABLE_VULKAN_RENDERDOC_CAPTURE", "1");
  void* library = openLibrary(wanted);
  if (!library) {
    if (wanted) log::warn("renderdoc: not found (is RenderDoc installed?); capture won't work");
    return false;
  }
  auto getApi = reinterpret_cast<pRENDERDOC_GetAPI>(symbol(library, "RENDERDOC_GetAPI"));
  void* api = nullptr;
  if (!getApi || !getApi(eRENDERDOC_API_Version_1_6_0, &api) || !api) {
    log::warn("renderdoc: the library is there but its API isn't (too old?)");
    return false;
  }
  api_ = static_cast<Api*>(api);
  api_->MaskOverlayBits(eRENDERDOC_Overlay_None, eRENDERDOC_Overlay_None);  // keep it out of screenshots
  int major = 0, minor = 0, patch = 0;
  api_->GetAPIVersion(&major, &minor, &patch);
  log::info("renderdoc {}.{}.{}: `capture` saves the next frame", major, minor, patch);
  return true;
}

void RenderDoc::startFrame(VkInstance instance, const std::filesystem::path& pathTemplate) {
  if (!api_) return;
  std::error_code ec;
  if (pathTemplate.has_parent_path()) std::filesystem::create_directories(pathTemplate.parent_path(), ec);
  const std::u8string u8 = pathTemplate.u8string();
  api_->SetCaptureFilePathTemplate(reinterpret_cast<const char*>(u8.c_str()));
  api_->StartFrameCapture(RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE(instance), nullptr);
}

std::string RenderDoc::endFrame(VkInstance instance) {
  if (!api_) return {};
  if (!api_->EndFrameCapture(RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE(instance), nullptr)) return {};
  const uint32_t n = api_->GetNumCaptures();
  if (n == 0) return {};
  uint32_t length = 0;
  api_->GetCapture(n - 1, nullptr, &length, nullptr);
  std::string file(length, '\0');
  api_->GetCapture(n - 1, file.data(), &length, nullptr);
  while (!file.empty() && file.back() == '\0') file.pop_back();
  return file;
}

}  // namespace bxbe
