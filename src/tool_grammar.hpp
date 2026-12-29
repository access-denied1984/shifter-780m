// Tool-call grammar: constrains decoding to well-formed Qwen XML tool calls.
//
// Lazy, like llama.cpp's trigger grammars: outside a call every token is allowed and the grammar
// costs nothing. The trigger token (`<tool_call>`, sampled freely outside a thinking block) starts
// a call; from there only the canonical form of the chat template's render_tool_calls is allowed:
//
//   <tool_call>\n<function=NAME>\n(<parameter=PARAM>\nVALUE</parameter>\n)*</function>\n</tool_call>
//
// NAME is one of the request's tools, PARAM one of that tool's declared parameters (any name when the
// schema declares none), each at most once, and `</function>` only once every required parameter is
// there. VALUE is free text up to the first `</parameter>` (the template writes it as value + "\n").
//
// The form has no escaping, so a value that quotes it (a file with an example call) may hold `</parameter>`
// too, and which one is the call's own cannot be known yet. Once a value spells `<parameter`, or text
// follows a `</parameter>`, the rest of the call is free text (State::quoted) and names and required
// parameters are no longer checked. A value also ends, and the call with it, at `</function>`, optional white
// space and the `</tool_call>` token, which quoted text never holds; for a quoted value that is the only end.
// For Qwen4 the server then finds the parameters (_whole_params in shifter_serve/output.py); for other models it
// still ends a value at the first `</parameter>`.
//
// Inside a call no special token is allowed except where the form spells it out, so neither a stop token
// (EOS included: a value ends as above or at max_tokens) nor a second `<tool_call>` can cut a call
// short. After `</tool_call>` the grammar is inactive again.
#pragma once
#include <bitset>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace eng {

class TokenBytes {
public:
  // bytes[i]: the UTF-8 bytes token i decodes to; special[i]: an added special token.
  void set(std::vector<std::string> bytes, std::vector<bool> special);
  bool loaded() const { return !bytes_.empty(); }
  size_t size() const { return bytes_.size(); }
  const std::string &bytes(uint32_t tok) const { return bytes_[tok]; }
  bool special(uint32_t tok) const { return special_[tok]; }

private:
  std::vector<std::string> bytes_;
  std::vector<bool> special_;
};

struct ToolSpec {
  static constexpr size_t kMaxParams = 64;   // ToolGrammar::State::used is a 64-bit set
  std::string name;
  bool anyParams = false;              // the schema declares no properties: any parameter name
  std::vector<std::string> params;     // declared parameter names (at most kMaxParams)
  std::vector<bool> required;          // per params[i]
};

struct GrammarSpec {
  uint32_t trigger = 0;                       // `<tool_call>`
  std::optional<uint32_t> thinkOpen;          // `<think>`: a block the model opens itself (needs thinkClose)
  std::optional<uint32_t> thinkClose;         // `</think>`: the trigger only counts after it
  bool inThink = false;                       // the prompt leaves a thinking block open
  std::vector<ToolSpec> tools;
};

class ToolGrammar {
public:
  enum class Mode : uint8_t { Free, Think, Lit, Name, Alt, PName, Value };

  struct State {
    Mode mode = Mode::Free;
    uint8_t next = 0;        // Lit: what follows the literal (a Next value)
    uint16_t lit = 0;        // Lit: index into the literal table
    uint16_t pos = 0;        // Lit: bytes matched
    bool paramDone = false;  // the call has a complete parameter
    bool quoted = false;     // Value: free text until the end of the call
    int16_t tool = -1;       // the call's tool once its name is closed
    std::string buf;         // Name / PName / Alt: bytes so far; Value: those of a tag it may be spelling
    uint64_t used = 0;       // bit i: params[i] of `tool` already given
  };

  // The grammar's verdict on the next token after a state. Most tokens are refused by their first
  // byte alone (one table lookup), so masking a whole vocabulary stays cheap inside a call.
  class Mask {
  public:
    bool operator()(uint32_t tok) const;
    // Only a few tokens pass (a literal, a name, a tag), as opposed to free text or no call at all.
    bool narrow() const;

  private:
    friend class ToolGrammar;
    Mask(const ToolGrammar &g, State s);
    const ToolGrammar *g_;
    State s_;
    std::bitset<256> first_;   // bytes a token may start with
  };

  ToolGrammar(const TokenBytes &vocab, GrammarSpec spec);

  State start() const;
  // The mask for the next token after `s`; only meaningful while active(s).
  Mask mask(const State &s) const { return Mask(*this, s); }
  // Whether `tok` may come next; on true `s` is advanced past it.
  bool advance(State &s, uint32_t tok) const;
  // The same for a token taken without the grammar's leave (a forced token): advances when it fits,
  // else drops back to the free state so decoding can go on.
  void force(State &s, uint32_t tok) const;
  static bool active(const State &s) { return s.mode != Mode::Free && s.mode != Mode::Think; }

private:
  enum Next : uint8_t { ToName, ToAlt, ToValue, ToFree };
  bool step(State &s, unsigned char c) const;
  bool valueMayGoOn(const State &s) const;   // after a `</parameter>` that may have been text of its value
  bool valueGoesOnWith(const State &s, unsigned char c) const;   // `c` shows that it was
  std::bitset<256> firstBytes(const State &s) const;
  bool requiredDone(const State &s) const;
  bool paramLeft(const State &s) const;   // another `<parameter=` can still name a parameter
  void enterLit(State &s, uint16_t lit, Next next) const;

  const TokenBytes &vocab_;
  GrammarSpec spec_;
  std::vector<std::string> lits_;   // literal table
};

} // namespace eng
