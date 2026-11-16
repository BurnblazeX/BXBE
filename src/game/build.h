#pragma once

// --- What kind of build and device this is, for defaults ---
namespace bxbe {

#ifdef BXBE_DEV
inline constexpr bool kDevBuild = true;  // hot reload, the control channel and the perf panel on
#else
inline constexpr bool kDevBuild = false;
#endif

#ifdef __ANDROID__
inline constexpr bool kTouch = true;  // a phone: touch buttons, half the render scale
#else
inline constexpr bool kTouch = false;
#endif

}  // namespace bxbe
