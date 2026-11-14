#pragma once

// --- Log ---
//
// One log for the engine: every line goes to stdout and, once open() has been
// called, to a file. The console (A00//02) reads the same lines.
#include <filesystem>
#include <format>
#include <string_view>

namespace bxbe::log {

enum class Level { Info, Warn, Error };

void open(const std::filesystem::path& file);
void close();
void write(Level level, std::string_view text);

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
