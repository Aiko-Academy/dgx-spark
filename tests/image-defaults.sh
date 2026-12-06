#!/usr/bin/env bash
# Offline witness: every shell script of the recipe names the image serve.sh serves. A script left on an older image
# checks or builds against files the overlays no longer replace (on 2026-12-06 serve/prepare.sh, still on v0.32.0,
# refused the v0.34.0 overlays during a pose). Read on every non-comment line of every *.sh, whatever the form of the
# assignment: a vllm/vllm-openai tag, read whole (suffix included), must be serve.sh's, and a line naming IMAGE_DIGEST
# with a sha256 must carry serve.sh's digest (this file, which names a wrong image on purpose, is left out). Then the
# comparison itself is run against a wrong expected image and must report mismatches.
# No Docker, no network.
#   tests/image-defaults.sh
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS=0; FAIL=0
ok()  { PASS=$((PASS + 1)); printf 'OK    %s\n' "$1"; }
non() { FAIL=$((FAIL + 1)); printf 'FAIL  %s\n' "$1"; }
want_image=$(sed -n 's/^IMAGE="\${IMAGE:-\(.*\)}"$/\1/p' "$REPO/serve/serve.sh")
want_digest=$(sed -n 's/^IMAGE_DIGEST="\${IMAGE_DIGEST:-\(.*\)}"$/\1/p' "$REPO/serve/serve.sh")
[ -n "$want_image" ] && [ -n "$want_digest" ] && ok "serve.sh serves $want_image, ${want_digest:0:15}..." \
  || non "serve.sh defaults unreadable"

scan() {  # $1 expected image, $2 expected digest: prints one line per reference read, "same" or "DIFF", file, value
  local img="$1" dig="$2" f rel line v t shas
  while IFS= read -r f; do
    rel=${f#"$REPO"/}
    while IFS= read -r line; do
      t=${line#"${line%%[![:space:]]*}"}   # the line without its leading blanks: a comment starts with #
      case "$t" in \#*) continue ;; esac
      for v in $(printf '%s\n' "$line" | grep -oE 'vllm/vllm-openai:[A-Za-z0-9_.-]+'); do
        [ "$v" = "$img" ] && echo "same $rel $v" || echo "DIFF $rel $v"
      done
      case "$line" in *IMAGE_DIGEST*)
        shas=$(printf '%s\n' "$line" | grep -oE 'sha256:[0-9a-f]{64}')
        for v in $shas; do
          [ "$v" = "$dig" ] && echo "same $rel ${v:0:15}..." || echo "DIFF $rel ${v:0:15}..."
        done
        # a default given to IMAGE_DIGEST must be a full sha256: an empty or short one pins nothing
        case "$line" in *'IMAGE_DIGEST:-'*|*'IMAGE_DIGEST:='*) [ -n "$shas" ] || echo "DIFF $rel IMAGE_DIGEST default without a sha256" ;; esac ;;
      esac
    done < "$f"
  done < <(find "$REPO" -name '*.sh' -not -path '*/.git/*' -not -path '*/results/*' -not -path "$REPO/tests/image-defaults.sh" | sort)
}

refs=$(scan "$want_image" "$want_digest")
while IFS= read -r r; do
  [ -n "$r" ] || continue
  case "$r" in same*) ok "${r#same }" ;; *) non "${r#DIFF } (serve.sh: $want_image, ${want_digest:0:15}...)" ;; esac
done <<< "$refs"
n=$(printf '%s\n' "$refs" | grep -cE '^(same|DIFF)')
[ "$n" -ge 5 ] && ok "$n image references read" || non "only $n image references read"
# the comparison itself, against a wrong expected image and digest: every reference must come out DIFF
wrong=$(scan "vllm/vllm-openai:v0.0.0" "sha256:$(printf '0%.0s' $(seq 64))" | grep -c '^DIFF')
[ "$wrong" = "$n" ] && ok "the comparison flags all $n references against a wrong expected image" \
  || non "the comparison flagged $wrong of $n references against a wrong expected image"
printf '\n%d OK, %d FAIL\n' "$PASS" "$FAIL"; [ "$FAIL" -eq 0 ]
