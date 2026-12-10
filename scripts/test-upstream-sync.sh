#!/usr/bin/env bash
#
# Self-contained tests for scripts/upstream-sync.sh. Each case builds a throwaway
# git repo (old upstream release v1, a "flex" branch with Flexion changes, a new
# upstream release v2), runs the real "merge" and "verify" subcommands against it,
# optionally damages the merge result the way past syncs did, and asserts the
# verify outcome.
#
#   bash scripts/test-upstream-sync.sh
#
# Needs only bash and git; no network, and no access to this repository's history.
set -euo pipefail

SYNC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/upstream-sync.sh"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/upstream-sync-test.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

# Isolate from the caller's git config (signing, hooks, default branch...).
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.com
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.com
export FLEX_REF=flex
unset UPSTREAM_SYNC_MARKERS_FILE OUT_DIR

PASSED=0 FAILED=0
TAB=$(printf '\t')

lines() { local i; for i in 1 2 3 4 5 6 7 8 9 10 11 12; do printf '%s line %s\n' "$1" "$i"; done; }

# Builds the fixture repo in $WORK/<name> and cd's into it, on a sync branch with
# v2 already merged by upstream-sync.sh merge.
#   a.txt  shared; flex adds FLEX-A (a marker) and flex-other; upstream edits top
#   b.txt  flex appends FLEX-B; upstream renames it to b2.txt
#   c.txt  flex deletes it; upstream leaves it alone
#   flexonly.txt  added by flex
setup() {
  local dir="$WORK/$1"
  mkdir -p "$dir" && cd "$dir"
  git init -q -b main .
  lines a > a.txt; lines b > b.txt; lines c > c.txt
  git add -A && git commit -q -m base && git tag v1

  git switch -q -c flex
  printf 'FLEX-A\nflex-other\n' >> a.txt
  printf 'FLEX-B\n' >> b.txt
  git rm -q c.txt
  echo flex > flexonly.txt
  mkdir -p .github
  printf 'a.txt%sFLEX-A\n' "$TAB" > .github/upstream-sync-flex-markers.txt
  git add -A && git commit -q -m flex

  git switch -q -c up v1
  { echo 'upstream header'; cat a.txt; } > a.tmp && mv a.tmp a.txt
  git mv b.txt b2.txt
  git add -A && git commit -q -m upstream && git tag v2

  git switch -q -c sync flex
  bash "$SYNC" merge v2 >/dev/null 2>&1
}

# check <name> <expected exit: 0|1> <expected substring in output>
check() {
  local name="$1" want="$2" needle="$3" out rc=0
  out=$(bash "$SYNC" verify 2>&1) || rc=$?
  if [ "$rc" = "$want" ] && printf '%s' "$out" | grep -q -F -- "$needle"; then
    printf 'ok    %s\n' "$name"; PASSED=$((PASSED + 1))
  else
    printf 'FAIL  %s (exit %s, wanted %s and "%s")\n' "$name" "$rc" "$want" "$needle"
    printf '%s\n' "$out" | sed 's/^/      /'
    FAILED=$((FAILED + 1))
  fi
  cd "$WORK"
}

commit_fix() { git add -A && git commit -q -m "$1"; }

setup clean
check "clean merge passes and follows upstream's rename" 0 "followed upstream rename: b.txt -> b2.txt"

setup clean-pass
check "clean merge reports PASS" 0 "upstream-sync verify: PASS"

setup silent-revert
git show v2:a.txt > a.txt; commit_fix "take upstream a.txt"
check "file byte-identical to upstream fails" 1 "REVERTED TO UPSTREAM: a.txt"

setup partial-drop
grep -v -x FLEX-A a.txt > a.tmp && mv a.tmp a.txt; commit_fix "lose half of a.txt"
check "partial drop caught by marker" 1 "MARKER MISSING: a.txt: FLEX-A"

setup deleted
git rm -q flexonly.txt; commit_fix "drop flexonly"
check "Flexion file deleted by the merge fails" 1 "MISSING: flexonly.txt"

setup resurrected
git show v1:c.txt > c.txt; commit_fix "bring c back"
check "file Flexion deleted coming back fails" 1 "RESURRECTED (Flexion deleted it): c.txt"

setup rename-revert
git show v2:b2.txt > b2.txt; commit_fix "take upstream b2"
check "Flexion change lost across upstream rename fails" 1 "REVERTED TO UPSTREAM (via upstream rename): b.txt -> b2.txt"

setup accepted
printf 'a.txt\n' > .github/upstream-sync-accept-upstream.txt
git show v2:a.txt > a.txt
printf 'a.txt%sheader\n' "$TAB" > .github/upstream-sync-flex-markers.txt
commit_fix "accept upstream a.txt"
check "accept-list entry suppresses the revert" 0 "accepted-upstream: a.txt"

setup pending-missing
printf 'a.txt%sFLEX-A\na.txt%sNOT-YET%spending: restore later\n' "$TAB" "$TAB" "$TAB" > .github/upstream-sync-flex-markers.txt
commit_fix "pending marker"
check "missing pending marker only warns" 0 "Pending marker still missing"

setup pending-present
printf 'a.txt%sFLEX-A%spending: restore later\n' "$TAB" "$TAB" > .github/upstream-sync-flex-markers.txt
commit_fix "pending marker satisfied"
check "satisfied pending marker asks for the flag to go" 0 "Pending marker is now present"

setup override
printf 'a.txt%sNOT-THERE\n' "$TAB" > "$WORK/markers-override.txt"
export UPSTREAM_SYNC_MARKERS_FILE="$WORK/markers-override.txt"
check "UPSTREAM_SYNC_MARKERS_FILE overrides HEAD's list" 1 "MARKER MISSING: a.txt: NOT-THERE"
unset UPSTREAM_SYNC_MARKERS_FILE

setup large-file
{ echo BIG-MARKER; i=0; while [ $i -lt 20000 ]; do echo "filler line $i"; i=$((i + 1)); done; } > big.txt
printf 'a.txt%sFLEX-A\nbig.txt%sBIG-MARKER\n' "$TAB" "$TAB" > .github/upstream-sync-flex-markers.txt
commit_fix "big file"
check "marker early in a large file is found (no SIGPIPE false miss)" 0 "upstream-sync verify: PASS"

setup conflict-markers
printf '<<<<<<< ours\nx\n=======\ny\n>>>>>>> theirs\n' >> a.txt; commit_fix "markers"
check "committed conflict markers fail" 1 "Conflict markers are still committed"

printf '\n%s passed, %s failed\n' "$PASSED" "$FAILED"
[ "$FAILED" = 0 ]
