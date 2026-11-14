#pragma once

// --- Log ---
//
// One log for the engine: every line goes to stdout and, once open() has been
// called, to a file. The console (A00//02) reads the same lines.
#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace bxbe::log {

enum class Level { Info, Warn, Error };

void open(const std::filesystem::path& file);
void close();
void write(Level level, std::string_view text);

// The last lines are kept for the console to show; `seq` counts up from 1.
struct Line {
  uint64_t seq = 0;
  Level level = Level::Info;
  std::string text;
};
std::vector<Line> since(uint64_t afterSeq);

template <class... A>
void info(std::format_string<A...> f, A&&... a) {
  write(Level::Info, std::format(f, std::forward<A>(a)...));
}
template <class... A>
void warn(std::format_string<A...> f, A&&... a) {
  write(Level::Warn, std::format(f, std::forward<A>(a)...));
}
template <class... A>
void error(std::format_string<A...> f, A&&... a) {
  write(Level::Error, std::format(f, std::forward<A>(a)...));
}

}  // namespace bxbe::log
