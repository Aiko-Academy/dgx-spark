#!/usr/bin/env bash
# Witness of serve/verify.sh against the running container: green as is, and red on two mutations of serve.sh (one
# vLLM argument removed, one mount removed), each made in a copy of the repository. A comparison that cannot fail
# proves nothing, and neither does a red that any copy gives: an unmodified copy built the same way (the control)
# lists the checks a copy fails for its own reasons (its paths, say), and a mutation counts as caught only when it
# fails a check the control passes.
# Read-only for the container; run it on the Spark with the configuration of the running service, the one serve.sh
# reads (environment variables, or a file named in SERVE_CONFIG; serve/config.example.env lists them):
#   SERVE_CONFIG=<the running service's configuration file> tests/equivalence-mutations.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
PASS=0; FAIL=0
ok()  { PASS=$((PASS + 1)); printf 'OK    %s\n' "$1"; }
non() { FAIL=$((FAIL + 1)); printf 'FAIL  %s\n' "$1"; }

"$REPO/serve/verify.sh" > "$TMP/as-is.log" 2>&1; rc=$?
[ $rc -eq 0 ] && ok "verify.sh green on the recipe as published ($(tail -1 "$TMP/as-is.log"))" \
  || { non "verify.sh red on the recipe as published"; grep FAIL "$TMP/as-is.log"; }

copie() {  # $1 = folder: serve/ copied, patches/ and build/ (when present) linked, as the repository lays them out
  mkdir -p "$1"; cp -R "$REPO/serve" "$1/"
  ln -s "$REPO/patches" "$1/patches"
  if [ -e "$REPO/build" ]; then ln -s "$REPO/build" "$1/build"; fi
}
checks_failed() {  # $1 = verify.sh log: the name of each FAIL check, its counts and details aside, one per line
  sed -n 's/^FAIL  //p' "$1" | sed -E 's/^([^:(]*).*/\1/; s/[[:space:]]+$//' | sort -u
}

# The control: an unmodified copy, built as the mutated ones are.
copie "$TMP/control"
"$TMP/control/serve/verify.sh" > "$TMP/control/verify.log" 2>&1; rc=$?
checks_failed "$TMP/control/verify.log" > "$TMP/control/failed"
CONTROL=listed
if [ ! -s "$TMP/control/failed" ] && [ $rc -eq 0 ]; then
  ok "control: verify.sh green on an unmodified copy ($(tail -1 "$TMP/control/verify.log"))"
elif [ ! -s "$TMP/control/failed" ]; then
  CONTROL=none
  non "control: verify.sh red on an unmodified copy without naming a check \
(exit $rc: $(tail -1 "$TMP/control/verify.log"))"
else
  ok "control: an unmodified copy fails $(grep -c '' "$TMP/control/failed") check(s), which cannot witness a mutation"
  sed 's/^/    control fails: /' "$TMP/control/failed"
fi

mutate() {  # $1 = name, $2 = sed expression applied to serve.sh in a copy of the repository
  local copy="$TMP/$1" new
  if [ "$CONTROL" = none ]; then non "$1: not judged, the control named no check"; return; fi
  copie "$copy"
  sed -e "$2" "$REPO/serve/serve.sh" > "$copy/serve/serve.sh"
  if cmp -s "$REPO/serve/serve.sh" "$copy/serve/serve.sh"; then non "$1: the mutation changed nothing"; return; fi
  "$copy/serve/verify.sh" > "$copy/verify.log" 2>&1
  checks_failed "$copy/verify.log" > "$copy/failed"
  new="$(comm -13 "$TMP/control/failed" "$copy/failed")"
  if [ -n "$new" ]; then
    ok "$1: verify.sh red on a check the control passes ($(printf '%s' "$new" | tr '\n' ';' | sed 's/;/; /g'))"
  else non "$1: verify.sh fails no check the control passes"; fi
}
mutate "argument removed (--no-enable-flashinfer-autotune)" '/^  --no-enable-flashinfer-autotune$/d'
mutate "mount removed (token_id_scanner.py of stripped-eos)" '/-v "\$STRIPPED_EOS\/vllm-overlay\/parser\/engine\/token_id_scanner.py/d'
printf '\n%d OK, %d FAIL\n' "$PASS" "$FAIL"; [ "$FAIL" -eq 0 ]
