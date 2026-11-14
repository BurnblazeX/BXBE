// --- Cvars, the console and modules ---
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/module.h"

using namespace bxbe;
namespace fs = std::filesystem;

TEST_CASE("cvars parse, check their limits and refuse bad values") {
  CvarRegistry r;
  Cvar& b = r.addBool("gi", true, "global illumination");
  Cvar& i = r.addInt("rays", 4, 1, 64, "rays a texel");
  Cvar& f = r.addFloat("exposure", 1.0, 0.0, 8.0, "exposure");
  Cvar& e = r.addEnum("quality", "low", {"low", "high"}, "quality");
  Cvar& s = r.addString("name", "Bob", "a name");

  std::string error;
  CHECK(b.set("off"));
  CHECK_FALSE(b.getBool());
  CHECK_FALSE(b.set("maybe", &error));
  CHECK(error.find("0 or 1") != std::string::npos);

  CHECK(i.set("16"));
  CHECK(i.getInt() == 16);
  CHECK_FALSE(i.set("65", &error));
  CHECK(i.getInt() == 16);
  CHECK_FALSE(i.set("3.5"));

  CHECK(f.set("0.25"));
  CHECK(f.getFloat() == 0.25);
  CHECK(f.text() == "0.25");
  CHECK_FALSE(f.set("-1"));

  CHECK(e.set("HIGH"));
  CHECK(e.getString() == "high");
  CHECK_FALSE(e.set("ultra"));

  CHECK(s.set("Bob the builder"));
  CHECK(quoteForConsole(s.text()) == "\"Bob the builder\"");
}

TEST_CASE("listeners run on a change, validators can refuse it") {
  CvarRegistry r;
  Cvar& c = r.addInt("level", 1, 0, 10, "a level");
  int calls = 0;
  c.onChange([&](Cvar&) { ++calls; });
  c.setValidator([](const Cvar&, std::string_view text, std::string* error) {
    if (text == "7") {
      *error = "not 7";
      return false;
    }
    return true;
  });
  c.set("2");
  c.set("2");  // unchanged: no call
  std::string error;
  CHECK_FALSE(c.set("7", &error));
  CHECK(error == "not 7");
  CHECK(calls == 1);
  c.reset();
  CHECK(calls == 2);
  CHECK(c.isDefault());
}

TEST_CASE("the config holds saved cvars off their default, and reads back") {
  CvarRegistry r;
  r.addBool("gi", true, "gi");
  r.addString("title", "a", "title");
  r.addInt("session_only", 0, 0, 9, "x", CvarSession);
  CHECK_FALSE(r.dirty());
  r.find("gi")->set("0");
  r.find("title")->set("two words; and \"quotes\"");
  r.find("session_only")->set("5");
  CHECK(r.dirty());
  const std::string config = r.configText();
  CHECK(config.find("set gi 0") != std::string::npos);
  CHECK(config.find("session_only") == std::string::npos);

  CvarRegistry r2;
  r2.addBool("gi", true, "gi");
  r2.addString("title", "a", "title");
  r2.addInt("session_only", 0, 0, 9, "x", CvarSession);
  Console c2(r2);
  std::istringstream lines(config);
  for (std::string line; std::getline(lines, line);) c2.exec(line, false);
  CHECK_FALSE(r2.find("gi")->getBool());
  CHECK(r2.find("title")->getString() == "two words; and \"quotes\"");
}

TEST_CASE("statements, comments and quotes") {
  CHECK(Console::splitStatements("set a 1; set b 2 // set c 3") == std::vector<std::string>{"set a 1", " set b 2 "});
  CHECK(Console::splitStatements("echo \"a;b\"; echo c") == std::vector<std::string>{"echo \"a;b\"", " echo c"});
  CHECK(Console::tokenize("set name \"Bob \\\"B\\\" Smith\"") ==
        std::vector<std::string>{"set", "name", "Bob \"B\" Smith"});
  CHECK(Console::splitStatements("   ").empty());
}

TEST_CASE("the command line becomes console lines") {
  CHECK(Console::fromCommandLine({"+set", "gi", "0", "+exec", "bench.cfg", "+echo", "two words"}) ==
        std::vector<std::string>{"set gi 0", "exec bench.cfg", "echo \"two words\""});
}

TEST_CASE("the console runs commands and cvars by name") {
  CvarRegistry r;
  r.addBool("gi", true, "global illumination");
  Console c(r);
  int ran = 0;
  c.addCommand("ping", "ping", "answers", [&](const CommandArgs& a, CommandOutput& out) {
    ++ran;
    out.print("pong " + std::to_string(a.size() - 1));
  });

  CommandOutput out = c.exec("ping x y", false);
  CHECK(out.ok);
  CHECK(out.text() == "pong 2");

  CHECK(c.exec("gi 0", false).ok);
  CHECK_FALSE(r.find("gi")->getBool());
  CHECK(c.exec("toggle gi", false).text() == "gi 1");
  CHECK(c.exec("gi", false).text().starts_with("gi = 1"));
  CHECK(c.exec("GI 0; ping", false).ok);  // names ignore case
  CHECK(ran == 2);

  out = c.exec("nonsense", false);
  CHECK_FALSE(out.ok);
  CHECK(out.lines.front().error);
  CHECK_FALSE(c.exec("gi 2", false).ok);
}

TEST_CASE("completion covers commands and cvars") {
  CvarRegistry r;
  r.addBool("gi", true, "gi");
  r.addBool("gi_rays", true, "rays");
  Console c(r);
  CHECK(c.complete("gi") == std::vector<std::string>{"gi", "gi_rays"});
  const auto e = c.complete("e");
  CHECK(std::find(e.begin(), e.end(), "echo") != e.end());
  CHECK(std::find(e.begin(), e.end(), "exec") != e.end());
}

TEST_CASE("exec runs a script, and stops at depth") {
  const fs::path dir = fs::temp_directory_path() /
                       ("bxbe_console_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(dir);
  std::ofstream(dir / "a.cfg") << "// a script\r\nset gi 0\r\necho done\r\n";
  std::ofstream(dir / "loop.cfg") << "exec loop.cfg\n";

  CvarRegistry r;
  r.addBool("gi", true, "gi");
  Console c(r);
  c.scriptDir = dir;
  CommandOutput out = c.exec("exec a.cfg", false);
  CHECK(out.ok);
  CHECK_FALSE(r.find("gi")->getBool());
  CHECK(out.text() == "done");

  out = c.exec("exec loop.cfg", false);
  CHECK_FALSE(out.ok);
  CHECK(out.text().find("too deep") != std::string::npos);
  CHECK_FALSE(c.exec("exec missing.cfg", false).ok);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

namespace {

struct TestModule : Module {
  std::string id;
  ModuleNeeds wants;
  int* enables;
  int* disables;
  TestModule(std::string name, ModuleNeeds needs, int* on, int* off)
      : id(std::move(name)), wants(std::move(needs)), enables(on), disables(off) {}
  std::string_view name() const override { return id; }
  std::string_view help() const override { return "a test module"; }
  std::string_view fallback() const override { return "nothing"; }
  ModuleNeeds needs() const override { return wants; }
  void enable() override { ++*enables; }
  void disable() override { ++*disables; }
};

}  // namespace

TEST_CASE("modules follow their cvar, the tier, the device and each other") {
  CvarRegistry r;
  ModuleRegistry m(r);
  int on = 0, off = 0;
  m.add(std::make_unique<TestModule>("lpv", ModuleNeeds{}, &on, &off));
  ModuleNeeds giNeeds;
  giNeeds.modules = {"lpv"};
  giNeeds.minTier = Tier::B;
  m.add(std::make_unique<TestModule>("gi", giNeeds, &on, &off));
  ModuleNeeds rtNeeds;
  rtNeeds.minTier = Tier::A;
  rtNeeds.device = {{"ray queries", [](const DeviceCaps& c) { return c.rayQuery; }}};
  m.add(std::make_unique<TestModule>("rt", rtNeeds, &on, &off));

  DeviceCaps caps;
  m.resolve(Tier::C, caps);
  CHECK(m.active("lpv"));
  CHECK_FALSE(m.active("gi"));
  CHECK(m.status()[1].why == "needs Tier B");

  m.resolve(Tier::B, caps);
  CHECK(m.active("gi"));

  // Turning off a need turns off what needs it, and back.
  r.find("lpv")->set("0");
  CHECK_FALSE(m.active("lpv"));
  CHECK_FALSE(m.active("gi"));
  CHECK(m.status()[1].why == "needs lpv");
  r.find("lpv")->set("1");
  CHECK(m.active("gi"));

  m.resolve(Tier::A, caps);
  CHECK_FALSE(m.active("rt"));
  CHECK(m.status()[2].why == "the device has no ray queries");
  caps.rayQuery = true;
  m.resolve(Tier::A, caps);
  CHECK(m.active("rt"));

  m.disableAll();
  CHECK(on == off);
}

TEST_CASE("a script saved with a byte-order mark still runs") {
  const fs::path file = fs::temp_directory_path() /
                        ("bxbe_bom_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                         ".cfg");
  std::ofstream(file, std::ios::binary) << "\xEF\xBB\xBF" << "set gi 0\r\n";
  CvarRegistry r;
  r.addBool("gi", true, "gi");
  Console c(r);
  CHECK(c.execFile(file).ok);
  CHECK_FALSE(r.find("gi")->getBool());
  std::error_code ec;
  fs::remove(file, ec);
}
