#!/bin/zsh
# norecipe-check.sh [MODEL...]: checks on a Mac that a run of pinned exports reads no recipe
# (docs/design/self-contained-exports.md). It makes the models' exports anew into a source of its
# own (their originals from ORIGINALS, a source read only: the sources' exports of before would be
# taken instead of made), pins them by their slots into a copy of models.yaml (bonsaiai-dev models
# pin), then prepares and runs each from an empty cache that has the originals but their weights,
# with BONSAIAI_DEV=norecipe, which tells every read of the recipes. It ends with the reads the
# daemon told (none is the pass).
#
# MODEL...: the models to check (default: the lightest of each use but image generation, whose
# compiles take hours on an M1: name them, Anima-Turbo FLUX.2-klein-4B, to check them too). WORK (default a new temporary directory) keeps the caches, the
# source and the logs. ORIGINALS: the source to take the originals from (required: the NAS read
# only, https://USER:PASSWORD@HOST/llm?insecure=true, never with writeback).
# The environment is set and empty where ~/.config/bonsaiai/.env would set it (its writeback source).
set -u
[ -n "${ORIGINALS:-}" ] || { sed -n '2,15p' "$0"; exit 2; }
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
work=${WORK:-$(mktemp -d)}
models=("$@")
if [ ${#models[@]} -eq 0 ]; then
	models=(YuNet RTMO-s RTMDet-tiny PP-OCRv6-small EfficientSAM-Ti DA3-SMALL moge-2-vits siglip2-base-patch16-224
		swift-f0 basic-pitch whisper-large-v3-turbo supertonic-3 LFM3-Audio-2B-TTS magenta-realtime-2-small
		MOSS-SoundEffect-v2.0-lut8 LFM3-1.7B LFM3-VL-2B LFM3-Audio-2B plamo-3-translate-0.8b plamo-embedding-1b d1-2B)
fi
mkdir -p "$work/bin" "$work/orig" "$work/cache" "$work/src" "$work/cfg"
(cd "$root" && go build -o "$work/bin/" ./cmd/...) || exit 1
unset HWNPU_MODEL_SOURCE HWNPU_MODEL_ALLOWLIST
export PATH="$work/bin:$PATH" BONSAIAI_MODEL_HUGGING_FACE=false XDG_CONFIG_HOME="$work/cfg" BONSAIAI_MODEL_ALLOWLIST=+nsfw BONSAIAI_MODEL_SOURCE_1=
target() { case $1 in supertonic-3) echo coreml ;; *) echo coreai ;; esac }

echo "== the originals, from ORIGINALS (read only)"
export BONSAIAI_CACHE="$work/orig" BONSAIAI_MODEL_SOURCE="$ORIGINALS"
for m in $models; do bonsaiai-dev models fetch "$m/$(target $m)" --chip M1 2>&1 | grep -E "error"; done

echo "== the exports anew, into $work/src"
ln -sfn "$work/orig/original" "$work/cache/original"
# ORIGINALS read only behind it: the originals a conversion reads that fetch left (one whose
# export ORIGINALS held: Anima's diffusers), its exports of an earlier version not taken
export BONSAIAI_CACHE="$work/cache" BONSAIAI_MODEL_SOURCE="file://$work/src?writeback=true" BONSAIAI_MODEL_SOURCE_1="$ORIGINALS"
for m in $models; do
	bonsaiai-dev models package "$m/$(target $m)" --chip M1 2>&1 | grep -E "ready|error"
	case $m in swift-f0|basic-pitch) bonsaiai-dev models package "$m/coreml" 2>&1 | grep -E "error" ;; esac
done
sleep 30 # the puts in the background

unset BONSAIAI_MODEL_SOURCE_1
echo "== pinned by their slots"
cp "$root/models.yaml" "$work/models.yaml"
bonsaiai-dev models pin --layer 1 --write "$work/models.yaml" 2>&1 | tail -1

echo "== prepared and run with no weights, every recipe read told"
mkdir -p "$work/run/cache" "$work/run/sock"
rsync -a --exclude '*.safetensors' --exclude '*.onnx' --exclude '*.tflite' --exclude '*.bin' --exclude '*.pt' --exclude '*.gguf' "$work/orig/original/" "$work/run/cache/original/"
export BONSAIAI_CACHE="$work/run/cache" BONSAIAI_DAEMON_SOCKET="$work/run/sock/d.sock" BONSAIAI_MODELS="$work/models.yaml" \
	BONSAIAI_MODEL_SOURCE="file://$work/src" BONSAIAI_DEV=norecipe
bonsaiaid serve > "$work/run/daemon.log" 2>&1 &
daemon=$!
trap 'kill $daemon 2>/dev/null' EXIT
sleep 2
T="$root/tools/coreai/prebuiltcheck/testdata"
run() { echo "-- $1"; shift; "$@" < /dev/null 2>&1 | grep -E "ready in|error|took" | cut -c1-140; }
run prepare bonsaiai models prepare -y -q --accept-license $models
for m in $models; do
	case $m in
	YuNet) run $m bonsaiai-image face-detect --score 0.5 "$T/person.png" ;;
	RTMO-s) run $m bonsaiai-image pose -m $m "$T/person.png" ;;
	RTMDet-tiny) run $m bonsaiai-image detect -m $m "$T/dog.png" ;;
	PP-OCRv6-small) run $m bonsaiai-image ocr -m $m "$T/text.png" ;;
	EfficientSAM-Ti) run $m bonsaiai-image segment -m $m -p 256,256 -o "$work/run/out" "$T/dog.png" ;;
	DA3-*|moge-*) run $m bonsaiai-image depth -m $m -o "$work/run/out" "$T/dog.png" ;;
	siglip2-*) run $m bonsaiai-image label -m $m -l dog,cat "$T/dog.png" ;;
	supertonic-3|LFM3-Audio-2B-TTS) run $m bonsaiai-audio tts -m $m -o "$work/run/$m.wav" "Hello, the weather is nice today." ;;
	whisper-*) run $m bonsaiai-audio transcribe -m $m "$work/run/supertonic-3.wav" ;;
	swift-f0) run $m bonsaiai-audio pitch -m $m "$work/run/supertonic-3.wav" ;;
	basic-pitch) run $m bonsaiai-audio notes -m $m "$work/run/supertonic-3.wav" ;;
	magenta-*|MOSS-*) run $m bonsaiai-audio generate -m $m -o "$work/run/$m.wav" "calm piano" ;;
	# a person with glasses: the image passes only if they are drawn (the prompt followed)
	Anima-*|FLUX.*|flux-*|Ming-*) run $m bonsaiai-image generate --accept-license -m $m --seed 1 -o "$work/run/$m.png" "a woman wearing glasses sitting at a wooden table in a cafe, photo" ;;
	LFM3-VL-*) run $m bonsaiai-chat chat -m $m --image "$T/dog.png" "What animal? One word." ;;
	LFM3-Audio-2B) run $m bonsaiai-chat chat -m $m --audio "$work/run/supertonic-3.wav" "What is said?" ;;
	d1-*) run $m sh -c "echo '{\"state\":{\"rain\":true},\"questions\":{\"w\":{\"type\":\"noul\",\"instructions\":\"Close the window?\"}}}' | bonsaiai-chat systemone -m $m -" ;;
	plamo-embedding-*) run $m sh -c "printf 'Tokyo is the capital of Japan.\n?capital\n/exit\n' | bonsaiai-chat search -m $m" ;;
	*) run $m bonsaiai-chat chat -m $m "Capital of Japan, one word." ;;
	esac
done
reads=$(grep -c 'norecipe: the recipes read' "$work/run/daemon.log")
echo "== the recipes read in the daemon: $reads (none is the pass; $work/run/daemon.log tells where)"
[ "$reads" -eq 0 ]
