#pragma once

// --- The console: commands and cvars by name (plan §7.1) ---
//
// One line can hold several statements split by ';'; "//" starts a comment;
// quotes keep spaces together. A statement is a command, or a cvar name alone
// (print it) or with a value (set it). The same lines come from the in-game
// console, config.cfg, `+set`/`+exec` on the command line and the control
// channel, which is why exec returns its output.
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/cvar.h"

namespace bxbe {

struct OutputLine {
  std::string text;
  bool error = false;
};

// The rest of a command's answer, when it comes after the command returns
// (a screenshot waits for its frame). The control channel holds its reply
// until done; the command logs the result itself.
struct Deferred {
  bool done = false;
  bool ok = true;
  std::vector<OutputLine> lines;

  void finish(bool success, std::string line) {
    lines.push_back({std::move(line), !success});
    ok = success;
    done = true;
  }
};

struct CommandOutput {
  using Line = OutputLine;
  std::vector<Line> lines;
  bool ok = true;  // false once any line failed
  std::shared_ptr<Deferred> deferred;  // set by a command that answers later

  void print(std::string text) { lines.push_back({std::move(text), false}); }
  void fail(std::string text) {
    lines.push_back({std::move(text), true});
    ok = false;
  }
  std::string text() const;  // the lines joined by newlines
};

using CommandArgs = std::vector<std::string>;  // [0] is the command's name
using CommandFn = std::function<void(const CommandArgs& args, CommandOutput& out)>;

class Console {
 public:
  explicit Console(CvarRegistry& cvars);

  void addCommand(std::string name, std::string usage, std::string help, CommandFn fn);
  bool hasCommand(std::string_view name) const;

  // Runs a line. `echo` logs it as "> line" first; every output line is logged.
  CommandOutput exec(std::string_view line, bool echo = true);
  // Runs a file line by line; a missing file fails.
  CommandOutput execFile(const std::filesystem::path& file, bool echo = false);

  // Cvar and command names starting with `prefix`, sorted.
  std::vector<std::string> complete(std::string_view prefix) const;

  // Where `exec name` looks: first `scriptDir`, then the working directory.
  std::filesystem::path scriptDir;

  CvarRegistry& cvars() { return cvars_; }

  static std::vector<std::string> splitStatements(std::string_view line);
  static std::vector<std::string> tokenize(std::string_view statement);
  // Quake-style program arguments ("+set", "gi", "0", "+exec", "a.cfg") as console lines.
  static std::vector<std::string> fromCommandLine(const std::vector<std::string>& args);

 private:
  struct Command {
    std::string usage;
    std::string help;
    CommandFn fn;
  };
  void run(const CommandArgs& args, CommandOutput& out);
  void runLine(std::string_view line, CommandOutput& out);
  void runFile(const std::filesystem::path& file, CommandOutput& out);
  void addBuiltins();

  CvarRegistry& cvars_;
  std::map<std::string, Command, std::less<>> commands_;
  int depth_ = 0;  // exec inside exec
};

}  // namespace bxbe
