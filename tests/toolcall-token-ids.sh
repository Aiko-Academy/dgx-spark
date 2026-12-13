#!/usr/bin/env bash
# The tool-call witness reads the generated token ids where the server puts them: vLLM returns them on the choice
# (choices[0].token_ids, with return_token_ids), another engine may return them in a top-level `tensorfold` block.
# Offline, no server. PY selects the interpreter (default python3).
#   tests/toolcall-token-ids.sh
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
FAIL=0
ok() { printf '  ok   %s\n' "$1"; }
ko() { printf '  FAIL %s\n' "$1"; FAIL=$((FAIL + 1)); }

out="$("$PY" -I - "$REPO/bench/toolcall.py" <<'PY' 2>&1
import importlib.util, sys
spec = importlib.util.spec_from_file_location("toolcall", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
f = getattr(m, "reply_token_ids", None)
if f is None:
    print("RESULT reply_token_ids absent"); sys.exit(0)
cases = [
    ("choices only", {"choices": [{"token_ids": [1, 2]}]}, [1, 2]),
    ("top-level tensorfold only", {"choices": [{}], "tensorfold": {"token_ids": [3]}}, [3]),
    ("choices wins over tensorfold", {"choices": [{"token_ids": [1]}], "tensorfold": {"token_ids": [3]}}, [1]),
    ("choices None falls back to tensorfold", {"choices": [{"token_ids": None}], "tensorfold": {"token_ids": [4, 5]}}, [4, 5]),
    ("neither", {"choices": [{"token_ids": None}], "tensorfold": {}}, None),
    ("tensorfold block not a dict", {"choices": [{}], "tensorfold": None}, None),
    ("tensorfold token_ids not a list", {"choices": [{}], "tensorfold": {"token_ids": "1,2"}}, None),
]
for name, d, want in cases:
    got = f(d)
    print(("RESULT ok " if got == want else "RESULT ko ") + name + ": " + repr(got) + " expected " + repr(want))
PY
)"
if printf '%s\n' "$out" | grep -q 'RESULT reply_token_ids absent'; then
  ko "reply_token_ids exists in bench/toolcall.py"
else
  ok "reply_token_ids exists in bench/toolcall.py"
fi
n_ok=$(printf '%s\n' "$out" | grep -c '^RESULT ok ')
n_ko=$(printf '%s\n' "$out" | grep -c '^RESULT ko ')
printf '%s\n' "$out" | grep '^RESULT ko ' | sed 's/^RESULT ko /  FAIL /'
if [ "$n_ok" -eq 7 ] && [ "$n_ko" -eq 0 ]; then ok "reply_token_ids: 7 of 7 cases"; else ko "reply_token_ids: $n_ok of 7 cases"; fi

# The chat path takes its ids through the function, so a TensorFold reply is not refused.
body="$(awk '/^def one_request\(/{on=1} on && /^def / && !/^def one_request\(/{on=0} on' "$REPO/bench/toolcall.py")"
if printf '%s\n' "$body" | grep -q 'reply_token_ids(d)'; then ok "one_request calls reply_token_ids(d)"; else ko "one_request calls reply_token_ids(d)"; fi
if printf '%s\n' "$body" | grep -q 'ch.get("token_ids")'; then ko "one_request no longer reads ch.get(\"token_ids\") itself"; else ok "one_request no longer reads ch.get(\"token_ids\") itself"; fi

# The self-check names both places, so a copy of the bench proves it carries the change.
sc="$("$PY" -I "$REPO/bench/toolcall.py" --self-check 2>&1)"; rc=$?
if [ "$rc" -eq 0 ]; then ok "toolcall.py --self-check exits 0"; else ko "toolcall.py --self-check exits 0 (rc $rc)"; fi
if printf '%s\n' "$sc" | grep -q 'tensorfold.token_ids' && printf '%s\n' "$sc" | grep -q 'choices\[0\].token_ids'; then
  ok "self-check names tensorfold.token_ids and choices[0].token_ids"
else
  ko "self-check names tensorfold.token_ids and choices[0].token_ids"
fi

printf '%s\n' "$([ $FAIL -eq 0 ] && echo 'toolcall token ids: all green' || echo "toolcall token ids: $FAIL red")"
[ $FAIL -eq 0 ]
