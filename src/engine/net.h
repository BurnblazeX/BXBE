#pragma once

// --- Local sockets for the control channel (plan §7.2) ---
//
// TCP on 127.0.0.1 only: the game listens, bxbe-ctl connects. Game traffic
// goes through GameNetworkingSockets in B7; this is just for tools.
#include <cstdint>
#include <string>
#include <string_view>

namespace bxbe::net {

using Socket = intptr_t;
inline constexpr Socket kInvalid = -1;

bool init();  // once per process (WSAStartup on Windows)

// Listens on 127.0.0.1:port without blocking. Port 0 picks a free one;
// `boundPort` says which.
Socket listenLocal(uint16_t port, uint16_t* boundPort, std::string* error);
Socket accept(Socket listener);  // kInvalid when nobody is waiting
Socket connectLocal(uint16_t port, std::string* error);

enum class Io { Data, WouldBlock, Closed };
Io receive(Socket s, std::string& into);  // appends what has arrived
bool sendAll(Socket s, std::string_view data);
bool waitReadable(Socket s, int timeoutMs);
void close(Socket s);

}  // namespace bxbe::net
