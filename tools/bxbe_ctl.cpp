// --- bxbe-ctl: run console lines in a running BXBE (plan §7.2) ---
//
//   bxbe-ctl gpuprofile
//   bxbe-ctl "screenshot C:/shots/view.png"
//   bxbe-ctl --json tiers
//   bxbe-ctl --port 27351 "set testpattern 0; gpuprofile"
//
// The words after the options are joined into one console line. With "-",
// lines are read from stdin, one reply each. Output lines go to stdout, error
// lines to stderr (or the raw JSON with --json).
// Exit codes: 0 fine, 1 a command failed, 2 no game to talk to or bad usage.
#include <charconv>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>

#include "engine/control.h"
#include "engine/net.h"

namespace {

using namespace bxbe;

int usage() {
  std::fprintf(stderr,
               "usage: bxbe-ctl [--port N] [--json] [--timeout S] <console line...>\n"
               "       bxbe-ctl [--port N] [--json] -     (lines from stdin)\n");
  return 2;
}

// Sends one line and prints its reply; returns the exit code for it.
int runLine(net::Socket s, const std::string& line, bool json, int timeoutMs) {
  if (!net::sendAll(s, line + "\n")) {
    std::fprintf(stderr, "bxbe-ctl: the game closed the connection\n");
    return 2;
  }
  std::string in;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
  size_t nl;
  while ((nl = in.find('\n')) == std::string::npos) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0 || !net::waitReadable(s, static_cast<int>(left.count()))) {
      std::fprintf(stderr, "bxbe-ctl: no reply within %d s\n", timeoutMs / 1000);
      return 2;
    }
    if (net::receive(s, in) == net::Io::Closed) {
      std::fprintf(stderr, "bxbe-ctl: the game closed the connection\n");
      return 2;
    }
  }
  const std::string reply = in.substr(0, nl);
  if (json) {
    std::printf("%s\n", reply.c_str());
  }
  ControlReply r;
  if (!parseControlReply(reply, &r)) {
    std::fprintf(stderr, "bxbe-ctl: the reply isn't the control channel's JSON: %s\n", reply.c_str());
    return 2;
  }
  if (!json) {
    for (const auto& l : r.lines) std::fprintf(l.error ? stderr : stdout, "%s\n", l.text.c_str());
  }
  return r.ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  uint16_t port = kDefaultControlPort;
  bool json = false;
  int timeoutS = 30;
  int i = 1;
  for (; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--port" && i + 1 < argc) {
      const std::string_view v = argv[++i];
      if (std::from_chars(v.data(), v.data() + v.size(), port).ec != std::errc{}) return usage();
    } else if (a == "--timeout" && i + 1 < argc) {
      const std::string_view v = argv[++i];
      if (std::from_chars(v.data(), v.data() + v.size(), timeoutS).ec != std::errc{} || timeoutS <= 0) return usage();
    } else if (a == "--json") {
      json = true;
    } else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else {
      break;
    }
  }
  if (i >= argc) return usage();

  std::string error;
  const net::Socket s = net::connectLocal(port, &error);
  if (s == net::kInvalid) {
    std::fprintf(stderr, "bxbe-ctl: %s\n", error.c_str());
    return 2;
  }
  int code = 0;
  if (std::string_view(argv[i]) == "-" && i + 1 == argc) {
    bool first = true;
    for (std::string line; std::getline(std::cin, line);) {
      if (first && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);  // PowerShell pipes a byte-order mark
      first = false;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      const int c = runLine(s, line, json, timeoutS * 1000);
      if (c == 2) {
        code = 2;
        break;
      }
      code = std::max(code, c);
    }
  } else {
    std::string line;
    for (; i < argc; ++i) line += (line.empty() ? "" : " ") + std::string(argv[i]);
    code = runLine(s, line, json, timeoutS * 1000);
  }
  net::close(s);
  return code;
}
