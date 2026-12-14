#pragma once

// --- The control channel (plan §7.2) ---
//
// A socket on 127.0.0.1 that takes console lines and answers each with one
// line of JSON: {"ok": true, "lines": [{"text": "...", "error": false}]}.
// bxbe-ctl is its client, so scripts and Claude can drive a running game
// from a shell. On in dev builds, off in shipped ones unless switched on
// (the control cvar). Anyone on this machine can use it, nobody else.
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/console.h"
#include "engine/net.h"

namespace bxbe {

inline constexpr uint16_t kDefaultControlPort = 27350;

// The reply for one line.
std::string controlReply(const CommandOutput& out);

// What bxbe-ctl reads back.
struct ControlReply {
  bool ok = false;
  std::vector<OutputLine> lines;
};
bool parseControlReply(std::string_view json, ControlReply* reply);

// Whether a line is an HTTP request's first ("POST / HTTP/1.1"): a web page
// reaching for the port. Its connection is closed unread, so a page can't
// run its body's lines as console commands (browsers send nothing else).
bool isHttpRequestLine(std::string_view line);

class ControlServer {
 public:
  ~ControlServer() { stop(); }

  bool start(uint16_t port, std::string* error);  // port 0 picks a free one
  void stop();
  bool running() const { return listener_ != net::kInvalid; }
  uint16_t port() const { return port_; }

  // Once a frame: accepts, reads lines, runs them, sends finished replies.
  void poll(Console& console);

 private:
  struct Client {
    net::Socket socket = net::kInvalid;
    std::string in;
    CommandOutput waiting;  // a reply held for its deferred part
    std::chrono::steady_clock::time_point since;
  };
  bool finishWaiting(Client& c);  // true when nothing is left waiting

  net::Socket listener_ = net::kInvalid;
  uint16_t port_ = 0;
  std::vector<Client> clients_;
};

}  // namespace bxbe
