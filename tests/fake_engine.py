#!/usr/bin/env python3
"""Worker process for test_restart_conversations: speaks the protocol of src/serve.cpp, its state is the token
sequence, its KV one token per position. A state-only restore is refused when the KV below it holds other
tokens. Signals act on it as on the C++ worker.

FAKE_LOG is the file it appends one line per op to. FAKE_SLEEP is a JSON object: op -> seconds it takes;
"hello" is the loading of the model, and a save has written its .tmp when it sleeps. FAKE_REPLY is the
length of a reply."""

import json
import os
import signal
import sys
import time

EOS = 248046
SLEEP = json.loads(os.environ.get("FAKE_SLEEP", "{}"))
REPLY = int(os.environ.get("FAKE_REPLY", "2"))


def log(text):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(f"{os.getpid()} {text}\n")


def say(reply):
    print(json.dumps(reply), flush=True)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    log("start")
    time.sleep(SLEEP.get("hello", 0))
    say({"ready": True, "capacity": 8192, "vocab": 16, "spec_k": 0, "vision": False, "caps": {"force_token": True}})
    seq, kv, snaps, left = [], [], {}, 0
    for line in sys.stdin:
        req = json.loads(line)
        op, slot, reply = req["op"], req.get("slot"), {"ok": True}
        log(op)
        if op != "save_snapshot":
            time.sleep(SLEEP.get(op, 0))
        if op == "reset":
            seq = []
        elif op == "feed":
            seq += req["ids"]
        elif op == "begin":
            left = REPLY
        elif op == "next":
            left -= 1
            reply = {"tok": 1, "consumed": True} if left >= 0 else {"tok": EOS, "consumed": False}
            seq += [1] * reply["consumed"]
        elif op == "snapshot":
            snaps[slot] = (list(seq), kv[:len(seq)] if req["kv"] else None)
        elif op == "restore":
            state, saved_kv = snaps[slot]
            kv = list(saved_kv or kv)
            reply["ok"] = kv[:len(state)] == state
            seq = list(state) if reply["ok"] else seq
        elif op == "save_snapshot":
            with open(req["path"] + ".tmp", "w") as f:
                json.dump(snaps[slot], f)
            time.sleep(SLEEP.get(op, 0))
            os.replace(req["path"] + ".tmp", req["path"])
        elif op == "load_snapshot":
            with open(req["path"]) as f:
                snaps[slot] = json.load(f)
        if op in ("feed", "next"):
            kv[:len(seq)] = seq
        say(reply)
    log("eof")


main()
