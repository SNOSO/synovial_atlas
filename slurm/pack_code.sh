#!/bin/bash
# Pack the code for a computer without git access to the repository (Alpine here): every committed file of
# the code folders, plus CODE_VERSION naming the commit, so each job's log can say which code ran, and the commits
# that record the conformal method in README.md, which conformal_check.py's held out stage asks for.
# Run on the computer with git, from the repo folder:
#   bash slurm/pack_code.sh
# It writes synovial_atlas_code_<commit>.tar.gz here. Copy that one file to the Alpine checkout and unpack it
# there (it replaces the code files and adds new ones; data, logs and config.local.sh are not in it):
#   tar xzf synovial_atlas_code_<commit>.tar.gz -C /projects/$USER/synovial_atlas
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
commit=$(git rev-parse --short HEAD)
changed=$(git status --porcelain --untracked-files=no -- phase1 phase2 synatlas slurm tests | wc -l | tr -d ' ')
if [ "$changed" != 0 ]; then
    echo "note: $changed code files have uncommitted changes; the pack holds the committed versions ($commit)"
fi
mkdir -p work
# conformal_records: for phase1/conformal_check.py's held out guard (its NOTE_COMMIT and MARKER), the commits after
# dcb9f55 in HEAD's history whose README.md diff adds the line "### Conformal calibration: recorded"
records=""
for c in $(git log --ancestry-path --format=%H dcb9f55..HEAD -- README.md); do
    if git show --format= --unified=0 "$c" -- README.md | grep -qxF '+### Conformal calibration: recorded'; then
        records="$records $c"
    fi
done
printf 'commit %s\ndate %s\nconformal_records%s\n' "$commit" "$(git log -1 --format=%cd --date=iso)" "$records" \
    > work/CODE_VERSION
out="synovial_atlas_code_${commit}.tar.gz"
git archive --format=tar.gz --add-file=work/CODE_VERSION -o "$out" HEAD \
    phase1 phase2 synatlas slurm tests README.md environment.yml
echo "wrote $out ($(du -h "$out" | cut -f1)), commit $commit"
