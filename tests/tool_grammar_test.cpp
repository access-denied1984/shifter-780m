// Unit tests of the tool-call grammar automaton (no GPU): `make test-grammar`.
#include "../src/sampler.hpp"
#include "../src/tool_grammar.hpp"

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace eng;

static int failures = 0;
#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);    \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)

// A small vocabulary: plain text pieces plus the special tokens the grammar cares about.
struct Vocab {
  TokenBytes table;
  std::map<std::string, uint32_t> id;
  std::vector<std::string> bytes;
  std::vector<bool> special;
  uint32_t add(const std::string &b, bool sp = false) {
    id[b + (sp ? "#sp" : "")] = uint32_t(bytes.size());
    bytes.push_back(b);
    special.push_back(sp);
    return uint32_t(bytes.size() - 1);
  }
  uint32_t operator[](const std::string &b) const { return id.at(b); }
  void done() { table.set(bytes, special); }
};

static Vocab makeVocab() {
  Vocab v;
  for (const char *p : {"\n", "<", "function", "=", "=read", "read", "_file", ">", "parameter", "=path",
                        "path", "/", "</", "</parameter>", "</function>", "src", ".py", "x", "hello world",
                        "\n</", "parameter>", "<parameter=", "count", "=count", "3", "<tool_call>", "(", "\")",
                        "\n<", "function=", "run", "_tests", "=run", "tool_call>", "free", "_tool"})
    v.add(p);
  v.add("<tool_call>", true);
  v.add("</tool_call>", true);
  v.add("<|im_end|>", true);
  v.add("</think>", true);
  v.add("<think>", true);
  v.done();
  return v;
}

static GrammarSpec makeSpec(const Vocab &v, bool inThink = false) {
  GrammarSpec g;
  g.trigger = v["<tool_call>#sp"];
  g.thinkClose = v["</think>#sp"];
  g.thinkOpen = v["<think>#sp"];
  g.inThink = inThink;
  g.tools = {ToolSpec{"read_file", false, {"path", "count"}, {true, false}},
             ToolSpec{"run_tests", false, {}, {}},
             ToolSpec{"free_tool", true, {}, {}}};
  return g;
}

// Feed a token sequence; returns how many tokens were accepted before the first refusal.
static size_t feed(const ToolGrammar &g, ToolGrammar::State &s, const std::vector<uint32_t> &toks) {
  for (size_t i = 0; i < toks.size(); ++i)
    if (!g.advance(s, toks[i]))
      return i;
  return toks.size();
}

int main() {
  Vocab v = makeVocab();
  auto T = [&](const std::string &b) { return v[b]; };
  const uint32_t TC = v["<tool_call>#sp"], TCE = v["</tool_call>#sp"], END = v["<|im_end|>#sp"],
                 THINK_CLOSE = v["</think>#sp"];
  ToolGrammar g(v.table, makeSpec(v));

  // A canonical call is accepted end to end, and the grammar is inactive again after it.
  {
    auto s = g.start();
    std::vector<uint32_t> call = {T("x"), TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"),
                                  T("\n"), T("<"), T("parameter"), T("=path"), T(">"), T("\n"), T("src"),
                                  T("/"), T("x"), T(".py"), T("\n"), T("</parameter>"), T("\n"), T("</function>"),
                                  T("\n"), TCE};
    CHECK(feed(g, s, call) == call.size());
    CHECK(!ToolGrammar::active(s));
    CHECK(g.advance(s, END));   // a stop is fine outside a call
  }
  // Outside a call everything is allowed, including the text a broken call would be made of.
  {
    auto s = g.start();
    CHECK(feed(g, s, {T("read"), T("("), T("\")"), END}) == 4);
  }
  // Right after the trigger only `\n<function=` may come: `read_file>` or `read_file(` are refused.
  {
    auto s = g.start();
    CHECK(g.advance(s, TC));
    auto t = s;
    CHECK(!g.advance(t, T("read")));
    t = s;
    CHECK(!g.advance(t, T("function")));
    CHECK(feed(g, s, {T("\n"), T("<"), T("function")}) == 3);
    t = s;
    CHECK(g.advance(t, T("=read")));   // `=` merged with the name is fine
    t = s;
    CHECK(g.advance(t, T("=")));       // so is a lone `=`
    t = s;
    CHECK(!g.advance(t, T("=path")));  // `=path`... is no tool's name prefix
  }
  // An unknown tool name is refused at the first byte that leaves every name; `>` needs a full name.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=")}) == 5);
    auto t = s;
    CHECK(!g.advance(t, T("x")));
    t = s;
    CHECK(g.advance(t, T("read")));
    auto u = t;
    CHECK(!g.advance(u, T(">")));      // `read` alone is not a tool
    CHECK(g.advance(t, T("_file")));
    CHECK(g.advance(t, T(">")));
  }
  // The missing `>` after the name (the failure left over by a prefix-only guard) cannot happen.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file")}) == 6);
    auto t = s;
    CHECK(!g.advance(t, T("\n")));
    CHECK(g.advance(s, T(">")));
  }
  // Parameters: declared names only, each once; `</function>` waits for the required one.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n")}) == 8);
    auto t = s;
    CHECK(!g.advance(t, T("</function>")));   // `path` is required
    t = s;
    CHECK(feed(g, t, {T("<parameter="), T("x")}) == 1);   // no parameter starts with `x`
    CHECK(feed(g, s, {T("<parameter="), T("count"), T(">"), T("\n"), T("3"), T("</parameter>"), T("\n")}) == 7);
    t = s;
    CHECK(feed(g, t, {T("<parameter="), T("count")}) == 1);   // `count` was given already
    t = s;
    CHECK(!g.advance(t, T("</function>")));
    CHECK(feed(g, s, {T("<parameter="), T("path"), T(">"), T("\n"), T("x"), T("</parameter>"), T("\n"),
                      T("</function>"), T("\n"), TCE}) == 10);
    CHECK(!ToolGrammar::active(s));
  }
  // A tool without parameters closes right away; a free schema takes any parameter name.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=run"), T("_tests"), T(">"), T("\n"),
                      T("</function>"), T("\n"), TCE}) == 11);
    auto t = g.start();
    CHECK(feed(g, t, {TC, T("\n"), T("<"), T("function"), T("="), T("free"), T("_tool"), T(">"), T("\n"),
                      T("<parameter="), T("hello world"), T(">"), T("\n"), T("x"), T("</parameter>"), T("\n"),
                      T("</function>"), T("\n"), TCE}) == 19);
    CHECK(!ToolGrammar::active(t));
  }
  // `<parameter=` is offered only while a parameter is left to name: never for a tool without
  // parameters, never once every parameter is given (else the call would reach a state allowing nothing).
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=run"), T("_tests"), T(">"), T("\n")}) == 8);
    auto t = s;
    CHECK(!g.advance(t, T("<parameter=")));
    t = s;
    CHECK(!g.advance(t, T("<")) || !g.advance(t, T("parameter")));
    CHECK(g.advance(s, T("</function>")));
    auto u = g.start();
    CHECK(feed(g, u, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                      T("<parameter="), T("path"), T(">"), T("\n"), T("x"), T("</parameter>"), T("\n"),
                      T("<parameter="), T("count"), T(">"), T("\n"), T("3"), T("</parameter>"), T("\n")}) == 22);
    t = u;
    CHECK(!g.advance(t, T("<parameter=")));
    CHECK(g.advance(u, T("</function>")));
  }
  // A value is free text, `<` and `</` included, up to `</parameter>`; specials are refused in it.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                      T("<parameter="), T("path"), T(">"), T("\n")}) == 12);
    CHECK(feed(g, s, {T("<"), T("</"), T("x"), T("hello world"), T("<tool_call>"), T("\n</"), T("parameter>")}) == 7);
    auto t = s;
    CHECK(g.advance(t, T("\n")));
    auto u = g.start();
    CHECK(feed(g, u, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                      T("<parameter="), T("path"), T(">"), T("\n"), T("x")}) == 13);
    CHECK(!g.advance(u, END));         // a stop cannot end a call inside a value
    CHECK(!g.advance(u, TC));          // nor can a second `<tool_call>`
  }
  // After `</parameter>` a newline and a tag go on with the call; anything else shows that it was text.
  const std::vector<uint32_t> params = {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                                        T("<parameter=")};
  {
    auto s = g.start();
    CHECK(feed(g, s, params) == params.size());
    CHECK(feed(g, s, {T("path"), T(">"), T("\n"), T("x"), T("</parameter>")}) == 5);
    CHECK(!g.mask(s).narrow());
    auto t = s;
    CHECK(feed(g, t, {T("x"), T("\n"), T("</parameter>"), T("\n"), T("</function>"), T("\n"), TCE}) == 7);
    CHECK(!ToolGrammar::active(t));
    CHECK(g.advance(s, T("\n")));
    t = s;
    CHECK(feed(g, t, {T("x"), T("</parameter>"), T("x")}) == 3);   // text on the next line, too
    t = s;
    CHECK(feed(g, t, {T("<parameter="), T("x")}) == 1);   // not a declared name
    t = s;
    CHECK(feed(g, t, {T("</"), T("x")}) == 1);
    t = s;
    CHECK(!g.advance(t, END));
  }
  // While the required `path` is missing, only the same line can show it; the next one has to name a parameter.
  {
    auto s = g.start();
    CHECK(feed(g, s, params) == params.size());
    CHECK(feed(g, s, {T("count"), T(">"), T("\n"), T("3"), T("</parameter>")}) == 5);
    auto t = s;
    CHECK(g.advance(t, T("x")));
    CHECK(g.advance(s, T("\n")));
    for (const char *piece : {"</", "\n", "x"}) {
      t = s;
      CHECK(!g.advance(t, T(piece)));
    }
    CHECK(g.advance(s, T("<parameter=")));
  }
  // A parameter closed twice is refused at once, whether or not a required one is missing.
  for (const char *name : {"path", "count"}) {
    auto s = g.start();
    CHECK(feed(g, s, params) == params.size());
    CHECK(feed(g, s, {T(name), T(">"), T("\n"), T("x"), T("</parameter>"), T("\n")}) == 6);
    CHECK(!g.advance(s, T("</parameter>")));
  }
  // A value that quotes a whole call goes on after it, whatever its parameters. The call ends at `</function>`
  // and the `</tool_call>` token; no other special token fits in between.
  {
    auto s = g.start();
    CHECK(feed(g, s, params) == params.size());
    CHECK(feed(g, s, {T("path"), T(">"), T("\n")}) == 3);
    const std::vector<uint32_t> example = {
        T("<tool_call>"), T("\n"), T("<"), T("function="), T("x"), T(">"), T("\n"),
        T("<parameter="), T("x"), T(">"), T("\n"), T("3"), T("\n"), T("</parameter>"), T("\n"),
        T("<parameter="), T("count"), T(">"), T("\n"), T("3"), T("\n"), T("</parameter>"), T("\n"),
        T("</function>"), T("\n"), T("</"), T("tool_call>"), T("\n")};
    CHECK(feed(g, s, example) == example.size());
    CHECK(ToolGrammar::active(s));
    for (uint32_t tok : {END, TC, TCE})
      CHECK(!g.mask(s)(tok));
    CHECK(feed(g, s, {T("</parameter>"), T("\n"), T("</function>"), T("\n")}) == 4);
    for (uint32_t tok = 0; tok < v.bytes.size(); ++tok)
      CHECK(g.mask(s)(tok) == (!v.special[tok] || tok == TCE));
    CHECK(g.advance(s, TCE));
    CHECK(!ToolGrammar::active(s));
  }
  // The same end closes a call whose last parameter was never closed.
  {
    auto s = g.start();
    CHECK(feed(g, s, params) == params.size());
    CHECK(feed(g, s, {T("path"), T(">"), T("\n"), T("x"), T("\n"), T("</function>"), T("\n"), TCE}) == 8);
    CHECK(!ToolGrammar::active(s));
  }
  // The call ends exactly at `</tool_call>`; inside a thinking block the trigger does not count.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=run"), T("_tests"), T(">"), T("\n"),
                      T("</function>"), T("\n")}) == 10);
    auto t = s;
    CHECK(!g.advance(t, T("tool_call>")));   // `</tool_call>` must come whole (as the token or as text)
    t = s;
    CHECK(feed(g, t, {T("</"), T("tool_call>")}) == 2);   // spelled as text it parses the same
    CHECK(!ToolGrammar::active(t));
    ToolGrammar gt(v.table, makeSpec(v, true));
    auto k = gt.start();
    CHECK(gt.advance(k, TC));
    CHECK(!ToolGrammar::active(k));
    CHECK(gt.advance(k, THINK_CLOSE));
    CHECK(gt.advance(k, TC));
    CHECK(ToolGrammar::active(k));
  }
  // A thinking block the model opens itself: `<tool_call>` inside it is just text.
  {
    auto s = g.start();
    CHECK(g.advance(s, v["<think>#sp"]));
    CHECK(g.advance(s, TC));
    CHECK(!ToolGrammar::active(s));
    CHECK(g.advance(s, T("read")));
    CHECK(g.advance(s, THINK_CLOSE));
    CHECK(g.advance(s, TC));
    CHECK(ToolGrammar::active(s));
  }
  // A forced token that does not fit drops the grammar back to free decoding.
  {
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n")}) == 2);
    g.force(s, T("x"));
    CHECK(!ToolGrammar::active(s));
  }
  // The mask's first-byte filter never refuses a token the full check accepts (and agrees otherwise),
  // in every state along a call that walks through each mode.
  {
    std::vector<uint32_t> call = {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                                  T("<parameter="), T("count"), T(">"), T("\n"), T("3"), T("</parameter>"), T("\n"),
                                  T("<parameter="), T("path"), T(">"), T("\n"), T("x"), T("</parameter>"), T("\n"),
                                  T("</function>"), T("\n"), TCE};
    auto s = g.start();
    for (uint32_t step : call) {
      auto mask = g.mask(s);
      bool any = false;
      for (uint32_t tok = 0; tok < v.bytes.size(); ++tok) {
        auto t = s;
        CHECK(mask(tok) == g.advance(t, tok));
        any = any || mask(tok);
      }
      CHECK(any);   // no state of a call is a dead end
      CHECK(g.advance(s, step));
    }
    ToolGrammar::State f = g.start();
    CHECK(feed(g, f, {TC, T("\n"), T("<"), T("function"), T("="), T("free"), T("_tool"), T(">"), T("\n"),
                      T("<parameter=")}) == 10);
    auto mask = g.mask(f);
    for (uint32_t tok = 0; tok < v.bytes.size(); ++tok) {
      auto t = f;
      CHECK(mask(tok) == g.advance(t, tok));
    }
  }
  // The sampler under a mask: the narrow (filter first) and wide (best first) paths give the same
  // distribution, it holds allowed tokens only, and greedy decoding takes the best allowed token.
  {
    std::vector<float> logits(v.bytes.size());
    for (size_t i = 0; i < logits.size(); ++i)
      logits[i] = float((i * 7919) % 23) / 3.0f;
    std::unordered_set<uint32_t> seen;
    auto s = g.start();
    CHECK(feed(g, s, {TC, T("\n"), T("<"), T("function"), T("=")}) == 5);   // a tool name comes next
    auto mask = g.mask(s);
    CHECK(mask.narrow());
    SampleParams sp;
    sp.temperature = 0.7f;
    sp.topK = 3;
    sp.topP = 1.0f;
    Allow narrow{mask, true}, wide{mask, false};
    auto a = sample_dist(logits, {}, sp, seen, &narrow), b = sample_dist(logits, {}, sp, seen, &wide);
    CHECK(!a.items.empty() && a.items.size() == b.items.size());
    for (size_t i = 0; i < a.items.size() && i < b.items.size(); ++i) {
      CHECK(a.items[i].first == b.items[i].first);
      CHECK(std::abs(a.items[i].second - b.items[i].second) < 1e-12);
      CHECK(mask(a.items[i].first));
    }
    sp.temperature = 0.0f;
    auto gr = sample_dist(logits, {}, sp, seen, &narrow);
    CHECK(gr.items.size() == 1 && mask(gr.items[0].first));
    uint32_t best = 0;
    for (uint32_t tok = 0; tok < logits.size(); ++tok)
      if (mask(tok) && (!mask(best) || logits[tok] > logits[best]))
        best = tok;
    CHECK(gr.items[0].first == best);
    CHECK(!g.mask(g.start()).narrow());
  }
  // Speculative verification stays lossless under the mask: a draft drawn from the masked draft
  // distribution q and checked against the masked target p (as serve.cpp's next_spec does) yields
  // exactly p, allowed tokens only, with a full-vocabulary and with a shortlist (idMap) draft.
  {
    std::vector<float> target(v.bytes.size()), draft(v.bytes.size());
    for (size_t i = 0; i < target.size(); ++i) {
      target[i] = float((i * 7919) % 23) / 4.0f;
      draft[i] = float((i * 104729) % 17) / 4.0f;
    }
    std::vector<uint32_t> shortlist;   // every other id, as an MTP draft vocabulary would be a subset
    for (uint32_t i = 0; i < v.bytes.size(); i += 2)
      shortlist.push_back(i);
    std::vector<float> draftShort;
    for (uint32_t id : shortlist)
      draftShort.push_back(draft[id]);
    std::unordered_set<uint32_t> seen;
    SampleParams sp;
    sp.temperature = 0.8f;
    sp.topK = 0;
    sp.topP = 1.0f;
    auto name = g.start();
    CHECK(feed(g, name, {TC, T("\n"), T("<"), T("function"), T("=")}) == 5);
    auto value = g.start();
    CHECK(feed(g, value, {TC, T("\n"), T("<"), T("function"), T("=read"), T("_file"), T(">"), T("\n"),
                          T("<parameter="), T("path"), T(">"), T("\n")}) == 12);
    auto quote = value;
    CHECK(feed(g, quote, {T("<parameter="), T("</function>"), T("\n")}) == 3);
    for (const auto *st : {&name, &value, &quote}) {
      auto mask = g.mask(*st);
      Allow allow{mask, mask.narrow()};
      const SparseDist p = sample_dist(target, {}, sp, seen, &allow);
      for (bool useShortlist : {false, true}) {
        const SparseDist q = useShortlist ? sample_dist(draftShort, shortlist, sp, seen, &allow)
                                          : sample_dist(draft, {}, sp, seen, &allow);
        CHECK(!p.items.empty() && !q.items.empty());
        std::mt19937_64 rng(42);
        std::map<uint32_t, double> freq;
        const int N = 200000;
        for (int i = 0; i < N; ++i) {
          uint32_t d = draw_dist(q, rng), corr = 0;
          uint32_t out = verify_sample(d, q, p, rng, corr) ? d : corr;
          freq[out] += 1.0 / N;
        }
        double worst = 0.0;
        for (const auto &[tok, pr] : p.items)
          worst = std::max(worst, std::abs(freq[tok] - pr));
        for (const auto &[tok, f] : freq) {
          (void)f;
          CHECK(mask(tok));
        }
        CHECK(worst < 0.01);   // 200k draws: sampling error ~1e-3
      }
    }
  }
  // A tool with more parameters than the state's bit set holds is refused up front.
  {
    GrammarSpec big = makeSpec(v);
    big.tools[0].params.assign(ToolSpec::kMaxParams + 1, "p");
    big.tools[0].required.assign(ToolSpec::kMaxParams + 1, false);
    bool threw = false;
    try {
      ToolGrammar gb(v.table, big);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw);
  }
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("tool grammar: all checks passed");
  return 0;
}
