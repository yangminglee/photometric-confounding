#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
TP="$ROOT/third_party"
CORE="$ROOT/src/pipeline_core_modules"
ENDODAC_COMMIT=22ec911b270d056fdd7f430474e4be407cce8287
IAT_COMMIT=c76472265247f47cea57649af28b15018bb64cb1

fetch() {
  local url=$1 dir=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then git clone --quiet "$url" "$dir"; fi
  git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || true
  git -C "$dir" checkout --quiet "$commit"
}

fetch https://github.com/BeileiCui/EndoDAC.git "$TP/EndoDAC" "$ENDODAC_COMMIT"
fetch https://github.com/cuiziteng/Illumination-Adaptive-Transformer.git "$TP/IAT" "$IAT_COMMIT"

for d in datasets models utils; do
  (cd "$TP/EndoDAC" && find "$d" -name '*.py') | while read -r f; do
    mkdir -p "$CORE/$(dirname "$f")"
    [ -e "$CORE/$f" ] || cp "$TP/EndoDAC/$f" "$CORE/$f"
  done
done
cp "$TP/EndoDAC/options.py" "$CORE/options.py"

mkdir -p "$CORE/models/iat/_iat_repo/model"
for f in IAT_main.py blocks.py global_net.py; do
  cp "$TP/IAT/IAT_enhance/model/$f" "$CORE/models/iat/_iat_repo/model/$f"
done

for p in "$TP"/patches/endodac_*.patch; do
  patch --quiet -d "$CORE" -p1 < "$p"
done
patch --quiet -d "$CORE/models/iat/_iat_repo/model" -p1 < "$TP/patches/iat_global_net.py.patch"
echo "third-party code assembled in $CORE"
