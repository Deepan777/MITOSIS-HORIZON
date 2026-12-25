#!/usr/bin/env python3
"""Two further agent workflow families, run live with a different model per role (X9).

  code:  plan the helper functions, write each one, really compile and run it,
         repair on failure, write and run a test, then integrate (a join).
  tools: plan tool calls, really execute them, interpret each result, check it,
         retry on failure, then answer from all results (a join).

How many children a node has and whether a repair happens is decided at run
time by model outputs and by real tool results. Every record carries `parent`
(the node whose completion created it) and `after` (other nodes it waits for).
Models are resident in this pod, so recorded times contain no loading.
Usage: agent.py SHARD SHARDS OUTDIR
"""
import http.client
import json
import random
import re
import subprocess
import sys
import time

PORT = {"large": 8081, "medium": 8082, "small": 8083}
MODEL = {"planner": "large", "aggregator": "large", "worker": "medium", "verifier": "small"}
N = 60

CODE = """parse a CSV line with quoted fields|convert Roman numerals to integers|merge overlapping intervals|validate an email address
compute a moving average|find the longest common prefix of strings|encode and decode run-length text|check balanced brackets
rotate a matrix by 90 degrees|format seconds as h:mm:ss|group anagrams|compute the edit distance of two words
flatten a nested list|count word frequencies in a text|find prime factors of an integer|convert temperatures between C, F and K
compute the median of a list|generate a multiplication table as text|parse a query string into a dict|sort version numbers
check whether a sudoku row is valid|convert an integer to binary without bin|compute compound interest|remove duplicate lines keeping order
wrap text at a given width|find the second largest number|compute the Levenshtein ratio|transpose a table given as lists
validate an ISBN-10 number|compute a checksum of a string|split a bill with tip among people|find missing numbers in a range
convert snake_case to camelCase|compute the day of the week from a date|interpolate missing values in a list|rank students by average mark
simulate a simple bank account|compress consecutive whitespace|compute a histogram as text bars|find all palindromic substrings
evaluate a postfix expression|convert a number to words up to 999|compute the dot product of sparse vectors|check if two rectangles overlap
build a simple inventory report|find the shortest path in a small grid|count vowels and consonants|compute a weighted grade
detect a cycle in a linked list given as next-indices|parse a time range such as 09:00-17:30|convert bytes to a readable size|compute the mode of a list
generate all subsets of a small list|validate a password policy|compute the greatest common divisor of a list|normalise phone numbers
summarise a list of expenses by category|find common elements of three lists|convert a list of pairs to a table|mask all but the last four digits""".replace("\n", "|").split("|")

FACTS = {
    "boiling point of ethanol c": 78.4, "boiling point of water c": 100, "speed of light km/s": 299792,
    "population of iceland": 383000, "population of malta": 535000, "height of everest m": 8849, "height of k2 m": 8611,
    "length of the nile km": 6650, "length of the rhine km": 1230, "area of france km2": 551695, "area of japan km2": 377975,
    "density of gold g/cm3": 19.3, "density of iron g/cm3": 7.87, "distance earth moon km": 384400,
    "year of the first moon landing": 1969, "year python was released": 1991, "calories in an apple": 95,
    "calories in a banana": 105, "marathon distance km": 42.195, "melting point of lead c": 327.5}
A = ["How much higher is Everest than K2, in feet?",
     "How many years passed between the first Moon landing and the release of Python?",
     "How long does light take from Earth to the Moon, in seconds?",
     "What is the mass of 12 cm3 of gold compared with the same volume of iron?",
     "How many bananas give the calories of 8 apples?",
     "How many times does the Rhine fit into the Nile, and what is the difference in miles?",
     "What are the boiling points of ethanol and water in Fahrenheit, and their difference?",
     "How many people per km2 would France have with the population of Malta?",
     "How many marathons fit into the length of the Rhine?",
     "Which is larger, Japan or France, and by what percentage?",
     "What is the melting point of lead in Kelvin and in Fahrenheit?",
     "How many Icelands of people equal three times the population of Malta?"]
B = ["Give every figure used.", "Check each figure before answering.", "Show the answer to two decimals.",
     "Also give the answer in metric units.", "State the calculation."]


def llm(role, prompt, seed, schema=None, n=160):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.7,
            "seed": seed, "cache_prompt": False}
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    c = http.client.HTTPConnection("127.0.0.1", PORT[MODEL[role]], timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    return r["choices"][0]["message"]["content"], r["usage"]


def arr(props, lo=1, hi=5):
    return {"type": "object", "required": ["items"], "properties": {"items": {
        "type": "array", "minItems": lo, "maxItems": hi,
        "items": {"type": "object", "required": list(props), "properties": props}}}}


STR = {"type": "string", "maxLength": 80}


def parse(text, default):
    try:
        return json.loads(text)
    except ValueError:                       # cut off at the token limit
        return default


class Flow:
    def __init__(self, rid, family, seed):
        self.rid, self.family, self.seed, self.rows = rid, family, seed, []

    def add(self, parent, role, model, fn, after=()):
        i, t = len(self.rows), time.monotonic()
        self.rows.append(None)
        out, use = fn()
        self.rows[i] = {"run_id": self.rid, "family": self.family, "node_id": i, "parent": parent, "after": list(after),
                        "role": role, "model": model, "s": time.monotonic() - t,
                        "tok_in": use.get("prompt_tokens", 0), "tok_out": use.get("completion_tokens", 0), "out": out[:1500]}
        return i, out

    def ask(self, parent, role, prompt, schema=None, n=160, after=()):
        self.seed += 1
        return self.add(parent, role, MODEL[role], lambda: llm(role, prompt, self.seed, schema, n), after)

    def tool(self, parent, fn):
        return self.add(parent, "tool", "none", lambda: (fn(), {}))


def run_python(code):
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=5)
        return "ok" if p.returncode == 0 else "error: " + p.stderr.strip()[-300:]
    except subprocess.TimeoutExpired:
        return "error: timed out"


def block(t):
    m = re.search(r"```(?:python)?\n(.*?)(?:```|\Z)", t, re.S)
    return m.group(1) if m else t


def code_flow(f, task):
    p, out = f.ask(None, "planner", f"We need a small Python module to {task}. List the functions to write "
                   "(as few as needed, each with a clear purpose).", arr({"name": STR, "purpose": STR}), 260)
    parts, ends = parse(out, {"items": [{"name": "main", "purpose": task}]})["items"], []
    for part in parts:
        w, src = f.ask(p, "worker", f"Write one Python function `{part['name']}`: {part['purpose']}. "
                       f"It is part of a module to {task}. Return only code.", n=220)
        for attempt in range(3):
            t, res = f.tool(w, lambda: run_python(block(src)))
            if res == "ok" or attempt == 2:
                break
            w, src = f.ask(t, "worker", f"This code fails.\n{block(src)[:700]}\n{res}\nReturn the corrected function only.", n=220)
        v, test = f.ask(t, "verifier", "Write two assert statements that test this function. Return only code.\n" + block(src)[:700], n=90)
        ends.append(f.tool(v, lambda: run_python(block(src) + "\n" + block(test))))
    passed = sum(res == "ok" for _, res in ends)
    f.ask(ends[-1][0], "aggregator", f"Write a release note for a module that can {task}. {passed} of {len(ends)} tests passed. "
          "Functions: " + ", ".join(x["name"] for x in parts) + ". Three sentences.", n=120, after=[i for i, _ in ends[:-1]])


def use_tool(kind, arg):
    if kind == "lookup":
        words = set(re.findall(r"[a-z0-9]+", arg.lower()))
        best = max(FACTS, key=lambda k: len(words & set(k.split())))
        return f"{best} = {FACTS[best]}" if len(words & set(best.split())) >= 2 else "error: nothing found"
    if not re.fullmatch(r"[0-9eE+\-*/(). ]{1,80}", arg):
        return "error: only numbers and + - * / ( ) are accepted"
    try:
        p = subprocess.run([sys.executable, "-I", "-c", f"print({arg})"], capture_output=True, text=True, timeout=5)
        return p.stdout.strip()[:60] or "error: " + p.stderr.strip()[-80:]
    except subprocess.TimeoutExpired:
        return "error: timed out"


def tool_flow(f, q):
    step = {"tool": {"enum": ["lookup", "calculate"]}, "argument": STR}
    p, out = f.ask(None, "planner", f"Question: {q}\nPlan the tool calls. `lookup` takes a short phrase such as 'height of everest m'. "
                   "`calculate` takes an arithmetic expression with numbers only.", arr(step, hi=6), 260)
    ends = []
    for s in parse(out, {"items": [{"tool": "lookup", "argument": q}]})["items"]:
        parent, kind, arg = p, s["tool"], s["argument"]
        for _ in range(3):
            t, res = f.tool(parent, lambda: use_tool(kind, arg))
            w, out = f.ask(t, "worker", f"Question: {q}\nTool {kind}('{arg}') returned: {res}\nState the finding. "
                           "If it is an error, ask for a retry with a better argument.",
                           {"type": "object", "required": ["finding", "retry", "tool", "argument"],
                            "properties": {"finding": STR, "retry": {"type": "boolean"}, **step}}, 120)
            r = parse(out, {"finding": res, "retry": False})
            if not r["retry"]:
                break
            parent, kind, arg = w, r["tool"], r["argument"]
        v, _ = f.ask(w, "verifier", f"Question: {q}\nFinding: {r['finding']}\nTool result: {res}\n"
                     "Does the finding agree with the tool result?",
                     {"type": "object", "required": ["agrees", "reason"],
                      "properties": {"agrees": {"type": "boolean"}, "reason": STR}}, 60)
        ends.append((v, r["finding"]))
    f.ask(ends[-1][0], "aggregator", f"Question: {q}\nFindings: " + "; ".join(e[1] for e in ends)
          + "\nWrite the reply to send to the customer, three sentences.", n=120, after=[e[0] for e in ends[:-1]])


def wait_for_models():
    for port in PORT.values():
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(1)


def main():
    shard, shards, outdir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    qs = [f"{a} {b}" for a in A for b in B]
    jobs = [("code", i, CODE[i]) for i in range(N)] + [("tools", i, qs[i]) for i in range(N)]
    random.Random(0).shuffle(jobs)
    wait_for_models()
    path = f"{outdir}/families-{shard}.jsonl"
    subprocess.Popen([sys.executable, "-m", "http.server", "8000", "--directory", outdir],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        seen = {json.loads(line)["run_id"] for line in open(path)}
    except FileNotFoundError:
        seen = set()
    for family, i, text in jobs[shard::shards]:
        rid = f"{family}-{i:02d}"
        if rid in seen:
            continue
        f = Flow(rid, family, 1000 * i + (500_000 if family == "tools" else 0))
        rec = {"run_id": rid, "family": family, "task": text, "error": None}
        try:
            (code_flow if family == "code" else tool_flow)(f, text)
            # one message written five times, as a crash and retry would write it (used by X10, not timed)
            ask = f"Write the message to send to the customer about this finished job, three sentences: {text}"
            rec["rewrites"] = [llm("aggregator", ask, f.seed + 100 + k, None, 120)[0] for k in range(5)]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["rows"] = [r for r in f.rows if r]
        with open(path, "a") as h:
            h.write(json.dumps(rec) + "\n")
        print(rid, len(rec["rows"]), rec["error"] or "", flush=True)
    print("SHARD DONE", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
