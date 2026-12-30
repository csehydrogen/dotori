#!/bin/sh
# Download only the two GGUF files supported by dotori. Works with macOS curl.
set -eu

usage() {
    cat <<'EOF'
Usage: tools/download.sh [--resume] [--mtp | --mtp-only] DIRECTORY

Default     Download the IQ3_S model (39.97 GB).
--mtp       Also download the optional MXFP4 prediction head (3.53 GB).
--mtp-only  Fetch only the prediction head.
--resume    Continue an existing .part or .partial file in place.

Completed files are checked with SHA-256 on every run and never overwritten.
EOF
}

fail() {
    printf 'download.sh: %s\n' "$*" >&2
    exit 1
}

directory=
mode=model
resume=no
for arg do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --resume) resume=yes ;;
        --mtp|--mtp-only)
            [ "$mode" = model ] || fail "Choose one MTP option."
            mode=$arg ;;
        -*) fail "Unknown option $arg" ;;
        *) [ -z "$directory" ] || fail "Expected one destination directory."
           directory=$arg ;;
    esac
done
if [ -z "$directory" ]; then usage >&2; exit 2; fi
mkdir -p "$directory"
CDPATH='' cd "$directory"
printf 'Destination: %s\n' "$PWD"

revision=e91443894077fb5c48c426c242fe05e277bf9137
base=https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/$revision

verify() {
    printf 'Checking SHA-256 of %s ...\n' "$1"
    printf '%s  %s\n' "$2" "$1" | shasum -a 256 -c - || fail "Checksum mismatch. Inspect $1 before retrying."
}

fetch() {
    file=$1
    size=$2
    checksum=$3
    partial=$file.$4
    for path in "$file" "$file.part" "$file.partial"; do
        [ ! -L "$path" ] || fail "Refusing to write through a symbolic link at $path"
    done
    if [ -e "$file" ]; then
        verify "$file" "$checksum"
        return
    fi

    # Older downloads used both suffixes. Never merge or truncate partial files.
    if [ -e "$file.part" ] && [ -e "$file.partial" ]; then
        fail "Found both $file.part and $file.partial. Keep just one before resuming."
    fi
    if [ -e "$file.part" ]; then partial=$file.part; fi
    if [ -e "$file.partial" ]; then partial=$file.partial; fi
    bytes=0
    if [ -e "$partial" ]; then
        [ -f "$partial" ] || fail "Expected a regular file at $partial"
        bytes=$(wc -c < "$partial" | tr -d ' ')
        [ "$bytes" -le "$size" ] || fail "$partial exceeds the expected size of $size bytes."
        if [ "$bytes" -lt "$size" ] && [ "$resume" != yes ]; then
            fail "Found $partial ($bytes bytes). Run again with --resume to continue."
        fi
    fi
    if [ "$bytes" -lt "$size" ]; then
        printf '%s | %s of %s bytes present, %s remaining\n' "$file" "$bytes" "$size" "$((size - bytes))"
        curl -q --proto '=https' --proto-redir '=https' --fail --location --show-error \
            --retry 6 --retry-delay 4 --connect-timeout 20 --speed-limit 16384 --speed-time 90 \
            --continue-at - --output "$partial" "$base/$file" ||
            fail "Download stopped. Run again with --resume to continue."
    fi
    verify "$partial" "$checksum"
    mv -n "$partial" "$file"
    [ ! -e "$partial" ] || fail "Refusing to replace $file"
    printf 'Ready: %s\n' "$file"
}

if [ "$mode" != --mtp-only ]; then
    fetch NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf 39965122144 \
        39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409 part
fi
if [ "$mode" != model ]; then
    fetch mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf 3530486464 \
        4942af977da20f2b75220d138f9bbbf43196831cc9ce42111c9b803b9dc879fd partial
fi
