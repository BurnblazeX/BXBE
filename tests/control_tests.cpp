// --- JSON, the control channel end to end, and PNG writing ---
#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "engine/console.h"
#include "engine/control.h"
#include "engine/json.h"
#include "engine/net.h"
#include "engine/rendertarget.h"

using namespace bxbe;

TEST_CASE("JSON parses what it should, and refuses what it shouldn't") {
  auto v = parseJson(R"( {"a": [1, 2.5, true, null], "b": {"c": "x\"yé\n"}} )");
  REQUIRE(v);
  REQUIRE(v->get("a"));
  CHECK(v->get("a")->asArray().size() == 4);
  CHECK(v->get("a")->asArray()[2].asBool());
  CHECK(v->get("b")->get("c")->asString() == "x\"y\xC3\xA9\n");
  CHECK_FALSE(parseJson("{\"a\": }"));
  CHECK_FALSE(parseJson("[1, 2"));
  CHECK_FALSE(parseJson("{} extra"));
  CHECK(parseJson(jsonString("tab\there \"quoted\" \\ back"))->asString() == "tab\there \"quoted\" \\ back");
}

TEST_CASE("a control reply round-trips") {
  CommandOutput out;
  out.print("line \"one\"");
  out.fail("line two");
  const std::string json = controlReply(out);
  CHECK(json.back() == '\n');
  CHECK(json.find('\n') == json.size() - 1);  // one line on the wire
  ControlReply r;
  REQUIRE(parseControlReply(json, &r));
  CHECK_FALSE(r.ok);
  REQUIRE(r.lines.size() == 2);
  CHECK(r.lines[0].text == "line \"one\"");
  CHECK_FALSE(r.lines[0].error);
  CHECK(r.lines[1].error);
  CHECK_FALSE(parseControlReply("{\"lines\": []}", &r));
}

namespace {

// Pumps the server until the client has a whole reply line (or gives up).
std::string exchange(ControlServer& server, Console& console, net::Socket client, const std::string& line) {
  REQUIRE(net::sendAll(client, line + "\n"));
  std::string in;
  for (int i = 0; i < 400 && in.find('\n') == std::string::npos; ++i) {
    server.poll(console);
    if (net::waitReadable(client, 5)) net::receive(client, in);
  }
  return in.substr(0, in.find('\n'));
}

}  // namespace

TEST_CASE("the control channel runs console lines and holds deferred replies") {
  CvarRegistry cvars;
  cvars.addBool("gi", true, "gi");
  Console console(cvars);
  std::shared_ptr<Deferred> later;
  console.addCommand("slow", "slow", "answers later", [&](const CommandArgs&, CommandOutput& out) {
    later = std::make_shared<Deferred>();
    out.deferred = later;
    out.print("started");
  });

  ControlServer server;
  std::string error;
  REQUIRE_MESSAGE(server.start(0, &error), error);  // a free port
  const net::Socket client = net::connectLocal(server.port(), &error);
  REQUIRE_MESSAGE(client != net::kInvalid, error);

  ControlReply r;
  REQUIRE(parseControlReply(exchange(server, console, client, "gi 0; gi"), &r));
  CHECK(r.ok);
  REQUIRE(r.lines.size() == 1);
  CHECK(r.lines[0].text.starts_with("gi = 0"));
  CHECK_FALSE(cvars.find("gi")->getBool());

  REQUIRE(parseControlReply(exchange(server, console, client, "nonsense"), &r));
  CHECK_FALSE(r.ok);

  // A deferred reply waits for its command to finish.
  REQUIRE(net::sendAll(client, "slow\n"));
  std::string in;
  for (int i = 0; i < 20; ++i) {
    server.poll(console);
    if (net::waitReadable(client, 2)) net::receive(client, in);
  }
  CHECK(in.empty());
  REQUIRE(later);
  later->finish(true, "finished");
  for (int i = 0; i < 400 && in.find('\n') == std::string::npos; ++i) {
    server.poll(console);
    if (net::waitReadable(client, 5)) net::receive(client, in);
  }
  REQUIRE(parseControlReply(in.substr(0, in.find('\n')), &r));
  CHECK(r.ok);
  REQUIRE(r.lines.size() == 2);
  CHECK(r.lines[0].text == "started");
  CHECK(r.lines[1].text == "finished");

  net::close(client);

  // A web page posting to the port: closed before its body's lines run.
  CHECK(isHttpRequestLine("POST / HTTP/1.1"));
  CHECK(isHttpRequestLine("GET /x?y HTTP/1.0"));
  CHECK_FALSE(isHttpRequestLine("gi 0"));
  CHECK_FALSE(isHttpRequestLine("echo HTTP/1.1"));
  const net::Socket page = net::connectLocal(server.port(), &error);
  REQUIRE_MESSAGE(page != net::kInvalid, error);
  REQUIRE(net::sendAll(page, "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\ngi 1\n"));
  for (int i = 0; i < 20; ++i) server.poll(console);
  CHECK_FALSE(cvars.find("gi")->getBool());
  net::close(page);

  server.stop();
  CHECK_FALSE(server.running());
}

TEST_CASE("PNGs are written from BGRA and RGBA, other formats refused") {
  const auto file = std::filesystem::temp_directory_path() /
                    ("bxbe_png_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     ".png");
  const uint8_t pixels[2 * 2 * 4] = {255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 255, 255, 255, 0};
  std::string error;
  REQUIRE(writePng(file, pixels, 2, 2, 8, VK_FORMAT_B8G8R8A8_SRGB, &error));
  std::ifstream in(file, std::ios::binary);
  char signature[8] = {};
  in.read(signature, 8);
  CHECK(std::string(signature + 1, 3) == "PNG");
  in.close();
  std::filesystem::remove(file);
  CHECK_FALSE(writePng(file, pixels, 2, 2, 8, VK_FORMAT_R16G16B16A16_SFLOAT, &error));
  CHECK(error.find("can't save") != std::string::npos);
}
