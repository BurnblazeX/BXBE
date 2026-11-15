#include "engine/log.h"

#include <cstdio>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#include <deque>
#include <fstream>
#include <mutex>

namespace bxbe::log {
namespace {
constexpr size_t kHistory = 4000;

std::mutex g_mutex;
std::ofstream g_file;
std::deque<Line> g_history;
uint64_t g_seq = 0;

const char* prefix(Level level) {
  switch (level) {
    case Level::Warn: return "warn: ";
    case Level::Error: return "error: ";
    default: return "";
  }
}
}  // namespace

void open(const std::filesystem::path& file) {
  std::lock_guard lock(g_mutex);
  g_file.close();
  g_file.open(file, std::ios::out | std::ios::trunc);
}

void close() {
  std::lock_guard lock(g_mutex);
  g_file.close();
}

void write(Level level, std::string_view text) {
  std::lock_guard lock(g_mutex);
#ifdef __ANDROID__
  // Android drops stdout: the log goes to logcat (adb logcat -s BXBE).
  const int priority = level == Level::Error ? ANDROID_LOG_ERROR : level == Level::Warn ? ANDROID_LOG_WARN : ANDROID_LOG_INFO;
  __android_log_print(priority, "BXBE", "%.*s", static_cast<int>(text.size()), text.data());
#else
  std::FILE* out = level == Level::Info ? stdout : stderr;
  std::fprintf(out, "%s%.*s\n", prefix(level), static_cast<int>(text.size()), text.data());
  std::fflush(out);
#endif
  if (g_file.is_open()) {
    g_file << prefix(level) << text << '\n';
    g_file.flush();
  }
  g_history.push_back({++g_seq, level, std::string(text)});
  if (g_history.size() > kHistory) g_history.pop_front();
}

std::vector<Line> since(uint64_t afterSeq) {
  std::lock_guard lock(g_mutex);
  std::vector<Line> out;
  for (const Line& l : g_history) {
    if (l.seq > afterSeq) out.push_back(l);
  }
  return out;
}

}  // namespace bxbe::log
