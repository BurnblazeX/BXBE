#include "engine/net.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <format>

namespace bxbe::net {
namespace {

#ifdef _WIN32
using Native = SOCKET;
bool wouldBlock() { return WSAGetLastError() == WSAEWOULDBLOCK; }
int lastError() { return WSAGetLastError(); }
void setNonBlocking(Native s) {
  u_long on = 1;
  ioctlsocket(s, FIONBIO, &on);
}
#else
using Native = int;
bool wouldBlock() { return errno == EAGAIN || errno == EWOULDBLOCK; }
int lastError() { return errno; }
void setNonBlocking(Native s) { fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK); }
#endif

Native native(Socket s) { return static_cast<Native>(s); }

sockaddr_in loopback(uint16_t port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  return a;
}

}  // namespace

bool init() {
#ifdef _WIN32
  static const bool ok = [] {
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
  }();
  return ok;
#else
  return true;
#endif
}

Socket listenLocal(uint16_t port, uint16_t* boundPort, std::string* error) {
  if (!init()) {
    if (error) *error = "sockets didn't start";
    return kInvalid;
  }
  Native s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == static_cast<Native>(kInvalid)) {
    if (error) *error = std::format("socket() failed ({})", lastError());
    return kInvalid;
  }
#ifdef _WIN32
  // Without this another program could take the same port alongside us.
  BOOL exclusive = TRUE;
  setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&exclusive), sizeof(exclusive));
#else
  int reuse = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
  sockaddr_in a = loopback(port);
  if (::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(s, 4) != 0) {
    if (error) *error = std::format("can't listen on 127.0.0.1:{} ({}); is another BXBE running?", port, lastError());
    close(static_cast<Socket>(s));
    return kInvalid;
  }
  if (boundPort) {
    socklen_t len = sizeof(a);
    getsockname(s, reinterpret_cast<sockaddr*>(&a), &len);
    *boundPort = ntohs(a.sin_port);
  }
  setNonBlocking(s);
  return static_cast<Socket>(s);
}

Socket accept(Socket listener) {
  Native c = ::accept(native(listener), nullptr, nullptr);
  if (c == static_cast<Native>(kInvalid)) return kInvalid;
  setNonBlocking(c);
  return static_cast<Socket>(c);
}

Socket connectLocal(uint16_t port, std::string* error) {
  if (!init()) {
    if (error) *error = "sockets didn't start";
    return kInvalid;
  }
  Native s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == static_cast<Native>(kInvalid)) {
    if (error) *error = std::format("socket() failed ({})", lastError());
    return kInvalid;
  }
  sockaddr_in a = loopback(port);
  if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
    if (error) *error = std::format("nothing is listening on 127.0.0.1:{}; is BXBE running (with control 1)?", port);
    close(static_cast<Socket>(s));
    return kInvalid;
  }
  return static_cast<Socket>(s);
}

Io receive(Socket s, std::string& into) {
  char buffer[4096];
  const auto n = ::recv(native(s), buffer, static_cast<int>(sizeof(buffer)), 0);
  if (n > 0) {
    into.append(buffer, static_cast<size_t>(n));
    return Io::Data;
  }
  if (n < 0 && wouldBlock()) return Io::WouldBlock;
  return Io::Closed;
}

bool sendAll(Socket s, std::string_view data) {
  while (!data.empty()) {
    const auto n = ::send(native(s), data.data(), static_cast<int>(data.size()), 0);
    if (n > 0) {
      data.remove_prefix(static_cast<size_t>(n));
    } else if (n < 0 && wouldBlock()) {
      waitReadable(s, 1);  // the peer is slow; give it a moment
    } else {
      return false;
    }
  }
  return true;
}

bool waitReadable(Socket s, int timeoutMs) {
#ifdef _WIN32
  WSAPOLLFD p{native(s), POLLRDNORM, 0};
  return WSAPoll(&p, 1, timeoutMs) > 0;
#else
  pollfd p{native(s), POLLIN, 0};
  return ::poll(&p, 1, timeoutMs) > 0;
#endif
}

void close(Socket s) {
  if (s == kInvalid) return;
#ifdef _WIN32
  ::closesocket(native(s));
#else
  ::close(native(s));
#endif
}

}  // namespace bxbe::net
