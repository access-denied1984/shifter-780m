#include "tool_grammar.hpp"

#include <stdexcept>
#include <utility>

namespace eng {

namespace {
const std::string kParamOpen = "<parameter", kParamClose = "</parameter>", kCallClose = "</tool_call>";
// Literal table indices.
constexpr uint16_t L_OPEN = 0, L_NL = 1, L_END = 2;
// Alternatives after a function name or a parameter.
const std::string kAltParam = "<parameter=", kAltEnd = "</function>";
} // namespace

void TokenBytes::set(std::vector<std::string> bytes, std::vector<bool> special) {
  if (bytes.size() != special.size())
    throw std::runtime_error("token table: bytes and special differ in length");
  bytes_ = std::move(bytes);
  special_ = std::move(special);
}

ToolGrammar::ToolGrammar(const TokenBytes &vocab, GrammarSpec spec)
    : vocab_(vocab), spec_(std::move(spec)), lits_{"\n<function=", "\n", "\n</tool_call>"} {
  if (!vocab_.loaded())
    throw std::runtime_error("tool grammar needs the token table");
  if (spec_.trigger >= vocab_.size() || (spec_.thinkClose && *spec_.thinkClose >= vocab_.size()) ||
      (spec_.thinkOpen && *spec_.thinkOpen >= vocab_.size()))
    throw std::runtime_error("tool grammar: token id out of range");
  if (spec_.tools.empty())
    throw std::runtime_error("tool grammar: no tools");
  for (const auto &t : spec_.tools) {
    if (t.name.empty() || t.name.find_first_of(">\n") != std::string::npos)
      throw std::runtime_error("tool grammar: bad tool name");
    if (t.required.size() != t.params.size())
      throw std::runtime_error("tool grammar: required and params differ in length");
    if (t.params.size() > ToolSpec::kMaxParams)
      throw std::runtime_error("tool grammar: too many parameters");
    for (const auto &p : t.params)
      if (p.empty() || p.find_first_of(">\n") != std::string::npos)
        throw std::runtime_error("tool grammar: bad parameter name");
  }
}

ToolGrammar::State ToolGrammar::start() const {
  State s;
  s.mode = spec_.inThink ? Mode::Think : Mode::Free;
  return s;
}

void ToolGrammar::enterLit(State &s, uint16_t lit, Next next) const {
  s.mode = Mode::Lit;
  s.lit = lit;
  s.next = next;
  s.pos = 0;
  s.buf.clear();
}

bool ToolGrammar::requiredDone(const State &s) const {
  const auto &t = spec_.tools[size_t(s.tool)];
  for (size_t i = 0; i < t.params.size(); ++i)
    if (t.required[i] && !(s.used >> i & 1))
      return false;
  return true;
}

bool ToolGrammar::paramLeft(const State &s) const {
  const auto &t = spec_.tools[size_t(s.tool)];
  const size_t n = t.params.size();
  const uint64_t all = n == ToolSpec::kMaxParams ? ~uint64_t(0) : (uint64_t(1) << n) - 1;
  return t.anyParams || s.used != all;
}

static bool isSpace(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

static bool startsWith(const std::string &whole, const std::string &prefix) {
  return whole.size() >= prefix.size() && whole.compare(0, prefix.size(), prefix) == 0;
}

bool ToolGrammar::valueMayGoOn(const State &s) const {
  if (!s.paramDone)
    return false;
  if (s.mode == Mode::Lit)
    return s.next == ToAlt;
  // On the next line a missing required parameter is due.
  return s.mode == Mode::Alt && s.buf.empty() && requiredDone(s);
}

bool ToolGrammar::valueGoesOnWith(const State &s, unsigned char c) const {
  // A tag has to be the call's own: the model sometimes closes a parameter twice.
  if (!valueMayGoOn(s) || c == '<')
    return false;
  if (s.mode == Mode::Alt)
    return true;
  return c != '\n' && (!isSpace(c) || requiredDone(s));
}

bool ToolGrammar::step(State &s, unsigned char c) const {
  if (valueGoesOnWith(s, c)) {
    s.mode = Mode::Value;
    s.quoted = true;
    s.buf.clear();
    return true;
  }
  switch (s.mode) {
  case Mode::Free:
  case Mode::Think:
    return true;
  case Mode::Lit: {
    const std::string &lit = lits_[s.lit];
    if (c != static_cast<unsigned char>(lit[s.pos]))
      return false;
    if (++s.pos < lit.size())
      return true;
    switch (s.next) {
    case ToName:
      s.mode = Mode::Name;
      s.buf.clear();
      break;
    case ToAlt:
      s.mode = Mode::Alt;
      s.buf.clear();
      break;
    case ToValue:
      s.mode = Mode::Value;
      s.buf.clear();
      break;
    case ToFree:
      s = State{};   // the call is complete; the trigger may start another one
      break;
    }
    return true;
  }
  case Mode::Name: {
    if (c == '>') {
      for (size_t i = 0; i < spec_.tools.size(); ++i)
        if (!s.buf.empty() && spec_.tools[i].name == s.buf) {
          s.tool = int16_t(i);
          s.used = 0;
          enterLit(s, L_NL, ToAlt);
          return true;
        }
      return false;
    }
    if (c == '\n')
      return false;
    s.buf.push_back(char(c));
    for (const auto &t : spec_.tools)
      if (startsWith(t.name, s.buf))
        return true;
    return false;
  }
  case Mode::Alt: {
    s.buf.push_back(char(c));
    const bool paramOk = paramLeft(s), endOk = requiredDone(s);
    if (paramOk && s.buf == kAltParam) {
      s.mode = Mode::PName;
      s.buf.clear();
      return true;
    }
    if (endOk && s.buf == kAltEnd) {
      enterLit(s, L_END, ToFree);
      return true;
    }
    return (paramOk && startsWith(kAltParam, s.buf)) || (endOk && startsWith(kAltEnd, s.buf));
  }
  case Mode::PName: {
    const auto &t = spec_.tools[size_t(s.tool)];
    if (c == '>') {
      if (s.buf.empty())
        return false;
      if (!t.anyParams) {
        size_t i = 0;
        while (i < t.params.size() && !(t.params[i] == s.buf && !(s.used >> i & 1)))
          ++i;
        if (i == t.params.size())
          return false;
        s.used |= uint64_t(1) << i;
      }
      enterLit(s, L_NL, ToValue);
      return true;
    }
    if (c == '\n' || c == '<')
      return false;
    s.buf.push_back(char(c));
    if (t.anyParams)
      return true;
    for (size_t i = 0; i < t.params.size(); ++i)
      if (!(s.used >> i & 1) && startsWith(t.params[i], s.buf))
        return true;
    return false;
  }
  case Mode::Value: {
    if (s.buf == kAltEnd && isSpace(c))
      return true;   // the `</tool_call>` token may still follow
    if (c == '<')
      s.buf.clear();
    else if (s.buf.empty())
      return true;
    s.buf.push_back(char(c));
    if (s.buf == kParamClose && !s.quoted) {
      s.paramDone = true;
      enterLit(s, L_NL, ToAlt);
      return true;
    }
    if (s.buf == kParamOpen)
      s.quoted = true;
    if (!startsWith(kParamOpen, s.buf) && !startsWith(kParamClose, s.buf) && !startsWith(kAltEnd, s.buf))
      s.buf.clear();
    return true;
  }
  }
  return false;
}

bool ToolGrammar::advance(State &s, uint32_t tok) const {
  if (tok >= vocab_.size())
    return false;
  if (s.mode == Mode::Free) {
    if (tok == spec_.trigger)
      enterLit(s, L_OPEN, ToName);
    else if (spec_.thinkOpen && spec_.thinkClose && tok == *spec_.thinkOpen)
      s.mode = Mode::Think;
    return true;
  }
  if (s.mode == Mode::Think) {
    if (spec_.thinkClose && tok == *spec_.thinkClose)
      s.mode = Mode::Free;
    return true;
  }
  const std::string &b = vocab_.bytes(tok);
  if (b.empty())
    return false;
  const bool special = vocab_.special(tok);
  if (special && s.mode == Mode::Value && s.buf == kAltEnd && b == kCallClose) {
    s = State{};
    return true;
  }
  State t = s;
  for (unsigned char c : b) {
    if (t.mode == Mode::Free)
      return false;   // the call ended inside this token: keep the boundary at `</tool_call>`
    if (special && (t.mode == Mode::Name || t.mode == Mode::PName || t.mode == Mode::Value))
      return false;   // stops, `<tool_call>`, `<think>`... cannot be part of a name or a value
    if (!step(t, c))
      return false;
  }
  s = std::move(t);
  return true;
}

std::bitset<256> ToolGrammar::firstBytes(const State &s) const {
  std::bitset<256> out;
  if (valueMayGoOn(s)) {
    out.set();   // step() refuses the few bytes that cannot follow
    return out;
  }
  // The byte after `prefix` in `word`, when `word` continues it.
  auto next = [&out](const std::string &word, const std::string &prefix) {
    if (word.size() > prefix.size() && startsWith(word, prefix))
      out.set(static_cast<unsigned char>(word[prefix.size()]));
  };
  switch (s.mode) {
  case Mode::Free:
  case Mode::Think:
  case Mode::Value:
    out.set();
    break;
  case Mode::Lit:
    out.set(static_cast<unsigned char>(lits_[s.lit][s.pos]));
    break;
  case Mode::Name:
    for (const auto &t : spec_.tools) {
      next(t.name, s.buf);
      if (!s.buf.empty() && t.name == s.buf)
        out.set('>');
    }
    break;
  case Mode::Alt:
    if (paramLeft(s))
      next(kAltParam, s.buf);
    if (requiredDone(s))
      next(kAltEnd, s.buf);
    break;
  case Mode::PName: {
    const auto &t = spec_.tools[size_t(s.tool)];
    if (t.anyParams) {
      out.set();
      out.reset('\n');
      out.reset('<');
      if (s.buf.empty())
        out.reset('>');
      break;
    }
    for (size_t i = 0; i < t.params.size(); ++i)
      if (!(s.used >> i & 1)) {
        next(t.params[i], s.buf);
        if (!s.buf.empty() && t.params[i] == s.buf)
          out.set('>');
      }
    break;
  }
  }
  return out;
}

ToolGrammar::Mask::Mask(const ToolGrammar &g, State s) : g_(&g), s_(std::move(s)), first_(g.firstBytes(s_)) {}

bool ToolGrammar::Mask::narrow() const {
  if (g_->valueMayGoOn(s_))
    return false;
  switch (s_.mode) {
  case Mode::Lit:
  case Mode::Name:
  case Mode::Alt:
    return true;
  case Mode::PName:
    return !g_->spec_.tools[size_t(s_.tool)].anyParams;
  default:
    return false;
  }
}

bool ToolGrammar::Mask::operator()(uint32_t tok) const {
  if (tok >= g_->vocab_.size())
    return false;
  if (active(s_)) {
    const std::string &b = g_->vocab_.bytes(tok);
    if (b.empty() || !first_.test(static_cast<unsigned char>(b[0])))
      return false;
  }
  State t = s_;
  return g_->advance(t, tok);
}

void ToolGrammar::force(State &s, uint32_t tok) const {
  State t = s;
  if (advance(t, tok))
    s = std::move(t);
  else
    s = State{};
}

} // namespace eng
