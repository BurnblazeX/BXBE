#pragma once

// --- Version ---
//
// The FortHex convention, A##//##a, as WebBXB's js/core/version.js:
//   A/B/C/R   Alpha, Beta, Candidate, Release
//   ##        major
//   //##      minor
//   a         hotfix, a = 1 (omitted when there is none)
// e.g. B28//03d is Beta, major 28, minor 3, hotfix 4. Each commit bumps it and
// leads its subject with it; perf work takes a hotfix letter.
namespace bxbe {
inline constexpr const char* VERSION = "A00//01";
}
