#include "engine/control.h"

#include <algorithm>
#include <format>

#include "engine/json.h"
#include "engine/log.h"

namespace bxbe {
namespace {

constexpr size_t kMaxClients = 8;
constexpr size_t kMaxLine = 64 * 1024;
constexpr auto kDeferredTimeout = std::chrono::seconds(30);

}  // namespace

std::string controlReply(const CommandOutput& out) {
  std::string j = std::format("{{\"ok\": {}, \"lines\": [", out.ok ? "true" : "false");
  for (size_t i = 0; i < out.lines.size(); ++i) {
    j += std::format("{}{{\"text\": {}, \"error\": {}}}", i ? ", " : "", jsonString(out.lines[i].text),
                     out.lines[i].error ? "true" : "false");
  }
  return j + "]}\n";
}

bool parseControlReply(std::string_view json, ControlReply* reply) {
  const auto v = parseJson(json);
  if (!v) return false;
  const JsonValue* ok = v->get("ok");
  const JsonValue* lines = v->get("lines");
  if (!ok || !ok->isBool() || !lines || !lines->isArray()) return false;
  reply->ok = ok->asBool();
  reply->lines.clear();
  for (const JsonValue& l : lines->asArray()) {
    const JsonValue* text = l.get("text");
    const JsonValue* error = l.get("error");
    if (!text || !text->isString()) return false;
    reply->lines.push_back({text->asString(), error && error->isBool() && error->asBool()});
  }
  return true;
}

bool ControlServer::start(uint16_t port, std::string* error) {
  stop();
  listener_ = net::listenLocal(port, &port_, error);
  if (listener_ == net::kInvalid) return false;
  log::info("control channel on 127.0.0.1:{} (bxbe-ctl)", port_);
  return true;
}

void ControlServer::stop() {
  for (Client& c : clients_) net::close(c.socket);
  clients_.clear();
  if (listener_ != net::kInvalid) {
    net::close(listener_);
    log::info("control channel closed");
  }
  listener_ = net::kInvalid;
}

bool ControlServer::finishWaiting(Client& c) {
  if (!c.waiting.deferred) return true;
  const bool timedOut = std::chrono::steady_clock::now() - c.since > kDeferredTimeout;
  if (!c.waiting.deferred->done && !timedOut) return false;
  if (c.waiting.deferred->done) {
    for (const auto& l : c.waiting.deferred->lines) c.waiting.lines.push_back(l);
    c.waiting.ok = c.waiting.ok && c.waiting.deferred->ok;
  } else {
    c.waiting.fail("timed out waiting for the command to finish");
  }
  net::sendAll(c.socket, controlReply(c.waiting));
  c.waiting = {};
  return true;
}

bool isHttpRequestLine(std::string_view line) {
  const size_t sp = line.find(' ');
  if (sp == 0 || sp == std::string_view::npos) return false;
  for (size_t i = 0; i < sp; ++i) {
    if (line[i] < 'A' || line[i] > 'Z') return false;  // a method: GET, POST, OPTIONS...
  }
  const size_t version = line.rfind(" HTTP/");
  return version != std::string_view::npos && version > sp;
}

void ControlServer::poll(Console& console) {
  if (listener_ == net::kInvalid) return;
  for (net::Socket s; (s = net::accept(listener_)) != net::kInvalid;) {
    if (clients_.size() >= kMaxClients) {
      net::close(s);
      continue;
    }
    clients_.push_back({s, {}, {}, {}});
  }

  for (Client& c : clients_) {
    if (!finishWaiting(c)) continue;
    bool open = true;
    for (;;) {
      const net::Io io = net::receive(c.socket, c.in);
      if (io == net::Io::WouldBlock) break;
      if (io == net::Io::Closed) {
        open = false;
        break;
      }
    }
    if (c.in.size() > kMaxLine && c.in.find('\n') == std::string::npos) open = false;  // not a console line
    // Run whole lines, in order; stop at one that answers later.
    size_t nl;
    while (c.waiting.deferred == nullptr && (nl = c.in.find('\n')) != std::string::npos) {
      std::string line = c.in.substr(0, nl);
      c.in.erase(0, nl + 1);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (isHttpRequestLine(line)) {
        log::warn("control channel: an HTTP request (a web page?) refused");
        c.in.clear();
        open = false;
        break;
      }
      log::info("ctl> {}", line);
      CommandOutput out = console.exec(line, false);
      if (out.deferred && !out.deferred->done) {
        c.waiting = std::move(out);
        c.since = std::chrono::steady_clock::now();
      } else {
        if (out.deferred) {
          for (const auto& l : out.deferred->lines) out.lines.push_back(l);
          out.ok = out.ok && out.deferred->ok;
        }
        if (!net::sendAll(c.socket, controlReply(out))) open = false;
      }
    }
    if (!open) {
      net::close(c.socket);
      c.socket = net::kInvalid;
    }
  }
  std::erase_if(clients_, [](const Client& c) { return c.socket == net::kInvalid; });
}

}  // namespace bxbe
