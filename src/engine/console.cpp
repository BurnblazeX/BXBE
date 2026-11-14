#include "engine/console.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <fstream>

#include "engine/log.h"

namespace bxbe {
namespace {

std::string lower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return out;
}

void logOutput(const CommandOutput& out) {
  for (const auto& line : out.lines) {
    if (line.error) {
      log::warn("{}", line.text);
    } else {
      log::info("{}", line.text);
    }
  }
}

constexpr int kMaxExecDepth = 8;

}  // namespace

Console::Console(CvarRegistry& cvars) : cvars_(cvars) { addBuiltins(); }

void Console::addCommand(std::string name, std::string usage, std::string help, CommandFn fn) {
  commands_[lower(name)] = Command{std::move(usage), std::move(help), std::move(fn)};
}

bool Console::hasCommand(std::string_view name) const { return commands_.contains(lower(name)); }

std::vector<std::string> Console::splitStatements(std::string_view line) {
  std::vector<std::string> out;
  std::string current;
  bool quoted = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char ch = line[i];
    if (quoted) {
      current += ch;
      if (ch == '\\' && i + 1 < line.size()) {
        current += line[++i];
      } else if (ch == '"') {
        quoted = false;
      }
    } else if (ch == '"') {
      quoted = true;
      current += ch;
    } else if (ch == ';') {
      out.push_back(std::move(current));
      current.clear();
    } else if (ch == '/' && i + 1 < line.size() && line[i + 1] == '/') {
      break;  // a comment to the end of the line
    } else {
      current += ch;
    }
  }
  out.push_back(std::move(current));
  std::erase_if(out, [](const std::string& s) {
    return std::all_of(s.begin(), s.end(), [](unsigned char ch) { return std::isspace(ch); });
  });
  return out;
}

std::vector<std::string> Console::tokenize(std::string_view statement) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < statement.size()) {
    while (i < statement.size() && std::isspace(static_cast<unsigned char>(statement[i]))) ++i;
    if (i >= statement.size()) break;
    std::string token;
    if (statement[i] == '"') {
      ++i;
      while (i < statement.size() && statement[i] != '"') {
        if (statement[i] == '\\' && i + 1 < statement.size()) ++i;
        token += statement[i++];
      }
      ++i;  // the closing quote (or the end)
    } else {
      while (i < statement.size() && !std::isspace(static_cast<unsigned char>(statement[i]))) token += statement[i++];
    }
    out.push_back(std::move(token));
  }
  return out;
}

std::vector<std::string> Console::fromCommandLine(const std::vector<std::string>& args) {
  std::vector<std::string> lines;
  for (const std::string& arg : args) {
    if (!arg.empty() && arg[0] == '+') {
      lines.push_back(arg.substr(1));
    } else if (!lines.empty()) {
      lines.back() += " " + quoteForConsole(arg);
    }
  }
  return lines;
}

std::string CommandOutput::text() const {
  std::string out;
  for (size_t i = 0; i < lines.size(); ++i) out += (i ? "\n" : "") + lines[i].text;
  return out;
}

CommandOutput Console::exec(std::string_view line, bool echo) {
  if (echo) log::info("> {}", line);
  CommandOutput out;
  runLine(line, out);
  logOutput(out);
  return out;
}

CommandOutput Console::execFile(const std::filesystem::path& file, bool echo) {
  if (echo) log::info("> exec {}", file.string());
  CommandOutput out;
  runFile(file, out);
  logOutput(out);
  return out;
}

void Console::runLine(std::string_view line, CommandOutput& out) {
  for (const std::string& statement : splitStatements(line)) {
    const CommandArgs args = tokenize(statement);
    if (!args.empty()) run(args, out);
  }
}

void Console::runFile(const std::filesystem::path& file, CommandOutput& out) {
  std::ifstream in(file);
  if (!in) return out.fail(std::format("can't open {}", file.string()));
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    if (first && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);  // a UTF-8 byte-order mark
    first = false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    runLine(line, out);
  }
}

void Console::run(const CommandArgs& args, CommandOutput& out) {
  const std::string name = lower(args[0]);
  if (auto it = commands_.find(name); it != commands_.end()) {
    it->second.fn(args, out);
    return;
  }
  if (Cvar* cvar = cvars_.find(name)) {
    if (args.size() == 1) {
      out.print(cvar->describe());
    } else if (args.size() == 2) {
      std::string error;
      if (!cvar->set(args[1], &error)) out.fail(error);
    } else {
      out.fail(std::format("{} takes one value; put quotes round text with spaces", name));
    }
    return;
  }
  out.fail(std::format("unknown command or cvar \"{}\" (try help)", args[0]));
}

std::vector<std::string> Console::complete(std::string_view prefix) const {
  const std::string p = lower(prefix);
  std::vector<std::string> out;
  for (const auto& [name, cmd] : commands_) {
    if (name.starts_with(p)) out.push_back(name);
  }
  for (const Cvar* cvar : cvars_.all()) {
    if (cvar->name().starts_with(p)) out.push_back(cvar->name());
  }
  std::sort(out.begin(), out.end());
  return out;
}

void Console::addBuiltins() {
  addCommand("help", "help [name]", "lists commands, or explains a command or cvar",
             [this](const CommandArgs& a, CommandOutput& out) {
               if (a.size() > 1) {
                 const std::string name = lower(a[1]);
                 if (auto it = commands_.find(name); it != commands_.end()) {
                   out.print(std::format("{}: {}", it->second.usage, it->second.help));
                 } else if (const Cvar* c = cvars_.find(name)) {
                   out.print(c->describe());
                 } else {
                   out.fail(std::format("no command or cvar \"{}\"", a[1]));
                 }
                 return;
               }
               out.print("commands (help <name> for one; cvars lists the variables):");
               for (const auto& [name, cmd] : commands_) out.print(std::format("  {}: {}", cmd.usage, cmd.help));
             });
  addCommand("set", "set <cvar> <value>", "sets a cvar", [this](const CommandArgs& a, CommandOutput& out) {
    if (a.size() != 3) return out.fail("usage: set <cvar> <value>");
    Cvar* c = cvars_.find(a[1]);
    if (!c) return out.fail(std::format("no cvar \"{}\"", a[1]));
    std::string error;
    if (!c->set(a[2], &error)) out.fail(error);
  });
  addCommand("reset", "reset <cvar>", "puts a cvar back to its default", [this](const CommandArgs& a, CommandOutput& out) {
    if (a.size() != 2) return out.fail("usage: reset <cvar>");
    Cvar* c = cvars_.find(a[1]);
    if (!c) return out.fail(std::format("no cvar \"{}\"", a[1]));
    std::string error;
    if (!c->set(c->defaultText(), &error)) out.fail(error);
  });
  addCommand("toggle", "toggle <cvar>", "flips a 0/1 cvar", [this](const CommandArgs& a, CommandOutput& out) {
    if (a.size() != 2) return out.fail("usage: toggle <cvar>");
    Cvar* c = cvars_.find(a[1]);
    if (!c) return out.fail(std::format("no cvar \"{}\"", a[1]));
    if (c->type() != CvarType::Bool) return out.fail(std::format("{} isn't 0/1", c->name()));
    std::string error;
    if (!c->set(c->getBool() ? "0" : "1", &error)) return out.fail(error);
    out.print(std::format("{} {}", c->name(), c->text()));
  });
  addCommand("cvars", "cvars [prefix]", "lists cvars and their values", [this](const CommandArgs& a, CommandOutput& out) {
    const std::string prefix = a.size() > 1 ? lower(a[1]) : "";
    for (const Cvar* c : cvars_.all()) {
      if (c->name().starts_with(prefix)) out.print(c->describe());
    }
  });
  addCommand("exec", "exec <file>", "runs a script of console lines", [this](const CommandArgs& a, CommandOutput& out) {
    if (a.size() != 2) return out.fail("usage: exec <file>");
    if (depth_ >= kMaxExecDepth) return out.fail("exec nested too deep");
    std::filesystem::path file(a[1]);
    if (file.is_relative() && !scriptDir.empty() && std::filesystem::exists(scriptDir / file)) file = scriptDir / file;
    ++depth_;
    runFile(file, out);
    --depth_;
  });
  addCommand("echo", "echo <text>", "prints text", [](const CommandArgs& a, CommandOutput& out) {
    std::string text;
    for (size_t i = 1; i < a.size(); ++i) text += (i > 1 ? " " : "") + a[i];
    out.print(text);
  });
}

}  // namespace bxbe
