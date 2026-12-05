#!/bin/sh
# Inkling-2-Mini's speed on a Mac's Neural Engine, the experts on the CPU, without its weights:
# a checkpoint of its shapes with random values is written on this machine once
# (TestSyntheticSpeedOnNeuralEngine: about 20 GB, in the directory below) and converted as the
# recipe converts the model; nothing is downloaded. Run from a checkout of the branch:
#
#	tools/inkling2/bench.sh [DIR]
#
# DIR (default build/inkling2/synth) holds the checkpoint and the programs: about 22 GB free
# needed. It runs, each twice in turn after a first run that converts and compiles them:
#   q1      the program of a token a call alone (prefill off, as on 16 GB)
#   prompt  that and the program of 128 tokens a call (prefill on): the prompt in one call
# a prompt of 33 tokens and BENCH_GEN (256) tokens after it, with BONSAIAI_DEV=moe.time (the
# experts' times, how much of them stayed in memory), and the machine's wired memory a minute in.
# The random router chooses its experts more evenly than the model's: where they do not all stay
# in memory, more are read than with the real weights.
set -eu
cd "$(dirname "$0")/../.."
dir=${1:-$PWD/build/inkling2/synth}
case $dir in /*) ;; *) dir=$PWD/$dir ;; esac
gen=${BENCH_GEN:-256}
mkdir -p "$dir"
log=$dir/bench-$(date +%Y%m%d-%H%M%S).log
{
	echo "# $(date)"
	sysctl -n machdep.cpu.brand_string
	echo "memory $(($(sysctl -n hw.memsize) / 1073741824)) GiB, $(df -h "$dir" | awk 'NR==2 {print $4}') free on the disk"
	sw_vers | tr '\n' ' '
	echo
	echo "commit $(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD)"
} | tee "$log"
go test -c -o "$dir/inkling2.test" ./internal/llm/inkling2

run() { # name prompt
	echo "== $1 $(date +%H:%M:%S)" | tee -a "$log"
	BONSAIAI_DEV=moe.time BONSAIAI_TEST_INKLING2_SYNTH="$dir" \
	BONSAIAI_TEST_INKLING2_GEN="$gen" BONSAIAI_TEST_INKLING2_PROMPT="$2" \
		"$dir/inkling2.test" -test.run TestSyntheticSpeedOnNeuralEngine -test.v -test.timeout 3h >"$dir/run.txt" 2>&1 &
	pid=$!
	sleep 60
	{ vm_stat | grep -E 'wired|free|compressor'; memory_pressure | tail -1; } | sed 's/^/  /' >>"$log"
	wait $pid || true
	grep -v aimodel "$dir/run.txt" | grep -E 'written in|converted|loaded|prompt of|generated|experts:|chain:|FAIL|panic|Error|not finite' | tee -a "$log"
}
run q1 0
run prompt 1
for i in 1 2; do
	run q1 0
	run prompt 1
done
echo "the log: $log"
