#!/usr/bin/env bash
# bench/idle_pass.py against a fake /metrics on loopback: no Docker, no server, bash and python3 only.
# A result file it cannot read (missing, relative or absolute, a folder, or not JSON) is named on one stderr line with
# the path tried and the error, before the usual verdict line, and the pass exits 6. A file read but without a sent
# count (not an object, no "requests" object, no "sent") gets its own line instead. A file with a count prints neither
# line, and the codes 0, 4, 5 and 6 keep their meaning.
#   tests/idle-pass-result.sh            (PY=python3.9 tests/idle-pass-result.sh to pick the interpreter)
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_REAL="$(cd "$REPO" && pwd -P)"
PY="${PY:-python3}"
FAIL=0
D="$(mktemp -d "${TMPDIR:-/tmp}/idle-pass-result.XXXXXX")"
echo "fixture: $D ($("$PY" --version 2>&1))"
D="$(cd "$D" && pwd)"   # the shell's own spelling: a TMPDIR ending in "/" leaves a "//" no absolute path carries
SRV=""
trap '[ -n "$SRV" ] && { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; }; rm -rf "$D"' EXIT

# The fake server: /metrics in the vLLM text format, /bump adds one finished request.
cat > "$D/fake_metrics.py" <<'PYEOF'
import http.server, sys
state = {"finished": 5}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/bump":
            state["finished"] += 1
            body = b"ok\n"
        elif self.path == "/metrics":
            body = ('# HELP vllm:request_success_total fake\n'
                    'vllm:request_success_total{finished_reason="stop",model_name="m"} %d\n'
                    'vllm:num_requests_running{model_name="m"} 0\n'
                    'vllm:num_requests_waiting{model_name="m"} 0\n' % state["finished"]).encode()
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(str(srv.server_address[1]))
import os; os.replace(sys.argv[1] + ".tmp", sys.argv[1])
srv.serve_forever()
PYEOF
"$PY" -I "$D/fake_metrics.py" "$D/port" & SRV=$!
for _ in $(seq 50); do [ -s "$D/port" ] && break; sleep 0.1; done
[ -s "$D/port" ] || { echo "FAIL: fake /metrics server did not start"; exit 1; }
PORT="$(cat "$D/port")"
BUMP=("$PY" -I -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1]).read()' "http://127.0.0.1:$PORT/bump")

ELSE="$D/elsewhere"; mkdir -p "$ELSE/results" "$D/abs"
ELSE_REAL="$(cd "$ELSE" && pwd -P)"; D_REAL="$(cd "$D" && pwd -P)"

# OPTS: the idle_pass.py options of the next pass (no wait for rest by default).
OPTS=(--rest 0)
# pass <label> <result path> <command...>: runs idle_pass.py from $ELSE (not the recipe root, as in the incident),
# keeps its exit code in RC and its stderr in ERR.
pass() {
  local label="$1" result="$2"; shift 2
  ERR="$D/$label.err"
  (cd "$ELSE" && env -u VLLM_API_KEY -u VLLM_API_KEY_FILE -u SPARK_SSH VLLM_URL="http://127.0.0.1:$PORT" \
     "$PY" -I "$REPO/bench/idle_pass.py" "${OPTS[@]}" --result "$result" -- "$@" >/dev/null 2>"$ERR")
  RC=$?
}
ok() { printf 'ok    %s\n' "$1"; }
ko() { printf 'FAIL  %s\n' "$1"; sed 's/^/      stderr: /' "$ERR"; FAIL=$((FAIL + 1)); }
expect_rc() { [ "$RC" = "$2" ] && ok "$1: exit $2" || ko "$1: exit $2 expected, got $RC"; }
has_line() { grep -q -F -- "$2" "$ERR" && ok "$1: stderr has \"$2\"" || ko "$1: stderr lacks \"$2\""; }
lacks_line() { grep -q -F -- "$2" "$ERR" && ko "$1: stderr should not have \"$2\"" || ok "$1: stderr has no \"$2\""; }
NOTREAD="idle_pass: result file not read:"
NOCOUNT="idle_pass: result file without a requests count:"
VERDICT_EMPTY="idle_pass: empty or in error"
# once <case> <prefix>: exactly one stderr line carries the prefix, and that line starts with it
once() {
  local all start
  all="$(grep -c -F -- "$2" "$ERR")"; start="$(grep -c "^$2" "$ERR")"
  [ "$all" = 1 ] && [ "$start" = 1 ] && ok "$1: one line starts with \"$2\"" \
    || ko "$1: one line starting with \"$2\" expected, got $all carrying it and $start starting with it"
}
# line_has <case> <prefix> <text>...: the line with the prefix carries one of the texts (a path may be printed
# resolved or not)
line_has() {
  local c="$1" p="$2"; shift 2
  local line; line="$(grep -F -- "$p" "$ERR" | head -1)"
  for t in "$@"; do case "$line" in *"$t"*) ok "$c: the \"$p\" line names \"$t\""; return;; esac; done
  ko "$c: the \"$p\" line names none of: $*"
}
# first <case> <prefix>: the line with the prefix comes before the verdict line, which still follows
first() {
  local n v
  n="$(grep -n -F -- "$2" "$ERR" | head -1 | cut -d: -f1)"
  v="$(grep -n -F -- "$VERDICT_EMPTY" "$ERR" | head -1 | cut -d: -f1)"
  [ -n "$n" ] && [ -n "$v" ] && [ "$n" -lt "$v" ] && ok "$1: the verdict line follows the \"$2\" line" \
    || ko "$1: the \"$2\" line (line ${n:-none}) must precede the verdict line (line ${v:-none})"
}
# Pins quote the code of bench/idle_pass.py that keeps each behaviour, or the contract the unit adds:
#   exit 6           `if empty:` then `return 6`
#   exit 0, exit 5   `return rc if clean else 5`
#   exit 4           `print(f"idle_pass: no rest within {a.max_wait} s", ...)` then `return 4`
#   verdict line     `print(f"idle_pass: {verdict['verdict']} (sent {sent}, finished by the engine {delta}, ...`

# Case 1: missing file, relative path, run outside the recipe root (the incident of the register entry).
pass missing-rel results/missing-x.json true
expect_rc "missing, relative" 6                       # pinned by `if empty:` / `return 6`, kept
once "missing, relative" "$NOTREAD"                   # contract: "prints one line on stderr that starts with `idle_pass: result file not read:`"
line_has "missing, relative" "$NOTREAD" "$ELSE_REAL/results/missing-x.json" "$ELSE/results/missing-x.json"   # contract: "carries the absolute path it tried"
line_has "missing, relative" "$NOTREAD" "No such file or directory"                                         # contract: "and the error text" (strerror of ENOENT)
line_has "missing, relative" "$NOTREAD" "$REPO_REAL/results" "$REPO/results"                                # contract: "also names the folder where a bench writes a bare name (the recipe's results/)"
has_line "missing, relative" "$VERDICT_EMPTY"         # pinned by the verdict line print, kept
first "missing, relative" "$NOTREAD"                  # contract: "the existing verdict line still follows"

# Case 2: missing file, absolute path.
pass missing-abs "$D/abs/missing.json" true
expect_rc "missing, absolute" 6                       # pinned by `if empty:` / `return 6`, kept
once "missing, absolute" "$NOTREAD"                   # contract: "starts with `idle_pass: result file not read:`"
line_has "missing, absolute" "$NOTREAD" "$D/abs/missing.json" "$D_REAL/abs/missing.json"   # contract: "the absolute path it tried"
first "missing, absolute" "$NOTREAD"                  # contract: "the existing verdict line still follows"

# Case 3: a result file that is not JSON.
printf 'not json\n' > "$ELSE/results/bad.json"
pass not-json results/bad.json true
expect_rc "not JSON" 6                                # pinned by `if empty:` / `return 6`, kept
once "not JSON" "$NOTREAD"                            # contract: "missing, unreadable, not JSON"
line_has "not JSON" "$NOTREAD" "$ELSE_REAL/results/bad.json" "$ELSE/results/bad.json"   # contract: "the absolute path it tried"
line_has "not JSON" "$NOTREAD" "Expecting value"      # contract: "the error text" (json.JSONDecodeError on a non-JSON body)
first "not JSON" "$NOTREAD"                           # contract: "the existing verdict line still follows"

# Case 4: unreadable, a folder given as the result file.
mkdir -p "$ELSE/results/a-folder"
pass folder results/a-folder true
expect_rc "a folder" 6                                # pinned by `if empty:` / `return 6`, kept
once "a folder" "$NOTREAD"                            # contract: "missing, unreadable, not JSON"
line_has "a folder" "$NOTREAD" "$ELSE_REAL/results/a-folder" "$ELSE/results/a-folder"   # contract: "the absolute path it tried"
line_has "a folder" "$NOTREAD" "Is a directory"       # contract: "the error text" (strerror of EISDIR)
first "a folder" "$NOTREAD"                           # contract: "the existing verdict line still follows"

# Cases 5 to 8: read and parsed, but no sent count can be taken (top level not an object, "requests" missing,
# "requests" not an object, "requests" without "sent").
for shape in list:'[]' no-requests:'{}' requests-scalar:'{"requests": 5}' no-sent:'{"requests": {"errors": 0}}'; do
  name="${shape%%:*}"; body="${shape#*:}"
  printf '%s\n' "$body" > "$ELSE/results/$name.json"
  pass "shape-$name" "results/$name.json" true
  expect_rc "read, $name" 6                           # pinned by `if empty:` / `return 6`, kept
  lacks_line "read, $name" "$NOTREAD"                 # contract: "prints no \"not read\" line"
  once "read, $name" "$NOCOUNT"                       # contract: "one stderr line that starts with `idle_pass: result file without a requests count:`"
  line_has "read, $name" "$NOCOUNT" "$ELSE_REAL/results/$name.json" "$ELSE/results/$name.json"   # contract: "carries the absolute path"
  first "read, $name" "$NOCOUNT"                      # contract: "before the verdict line"
done

# Case 9: readable, one request sent and one finished by the engine: clean, the command's code.
printf '{"requests": {"sent": 1, "errors": 0}}\n' > "$ELSE/results/clean.json"
pass clean results/clean.json "${BUMP[@]}"
expect_rc "readable, clean" 0                         # pinned by `return rc if clean else 5`, kept
has_line "readable, clean" "idle_pass: clean (sent 1, finished by the engine 1"   # pinned by the verdict line print, kept
lacks_line "readable, clean" "$NOTREAD"               # contract: "A readable result file prints no such line"
lacks_line "readable, clean" "$NOCOUNT"               # contract: "A file with \"sent\": 0 is a count ... prints neither line"

# Case 10: readable, two sent and one finished: contaminated, 5.
printf '{"requests": {"sent": 2, "errors": 0}}\n' > "$ELSE/results/contaminated.json"
pass contaminated results/contaminated.json "${BUMP[@]}"
expect_rc "readable, contaminated" 5                  # pinned by `return rc if clean else 5`, kept
has_line "readable, contaminated" "idle_pass: contaminated"   # pinned by the verdict line print, kept
lacks_line "readable, contaminated" "$NOTREAD"        # contract: "A readable result file prints no such line"
lacks_line "readable, contaminated" "$NOCOUNT"        # contract: a file with a count "prints neither line"

# Case 11: readable, nothing sent: empty, 6, and neither line.
printf '{"requests": {"sent": 0, "errors": 0}}\n' > "$ELSE/results/empty.json"
pass empty results/empty.json true
expect_rc "readable, empty" 6                         # pinned by `if empty:` / `return 6`, kept
has_line "readable, empty" "$VERDICT_EMPTY"           # pinned by the verdict line print, kept
lacks_line "readable, empty" "$NOTREAD"               # contract: "A readable result file prints no such line"
lacks_line "readable, empty" "$NOCOUNT"               # contract: "A file with \"sent\": 0 is a count ... prints neither line"

# Case 12: no rest within --max-wait: 4, before any result is read, and neither line.
OPTS=(--max-wait 0)
pass no-rest results/never-written.json true
OPTS=(--rest 0)
expect_rc "no rest" 4                                 # pinned by the no-rest print, then `return 4`, kept
has_line "no rest" "idle_pass: no rest within 0 s"    # pinned by `print(f"idle_pass: no rest within {a.max_wait} s", ...)`, kept
lacks_line "no rest" "$NOTREAD"                       # contract: "codes 0, 4, 5 and 6 keep their current meaning"
lacks_line "no rest" "$NOCOUNT"                       # contract: "codes 0, 4, 5 and 6 keep their current meaning"

printf '\n%s\n' "$([ $FAIL -eq 0 ] && echo 'idle_pass result witness: all green' || echo "idle_pass result witness: $FAIL red")"
[ $FAIL -eq 0 ]
