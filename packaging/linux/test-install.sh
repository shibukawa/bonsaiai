#!/usr/bin/env bash
# Installs the .deb (with apt, sudo) and checks what it installed and that the commands run; starts
# bonsaiaid as a command does, installs the package again over it and checks that it exits for the
# new executable, then the same for the package's removal; and checks that nothing of it is left.
# The .rpm the same in Fedora's container (docker), without bonsaiaid. The release's build job runs
# it on Ubuntu:
#
#   packaging/linux/test-install.sh dist/bonsaiai_v0.6.0_linux_amd64.deb dist/bonsaiai_v0.6.0_linux_x86_64.rpm
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "usage: $0 DEB RPM" >&2
  exit 2
fi
deb=$(realpath "$1")
rpm=$(realpath "$2")
commands=(bonsaiai bonsaiai-agent bonsaiai-audio bonsaiai-chat bonsaiai-dev bonsaiai-image bonsaiai-server bonsaiaid)

ok() { echo "ok: $*"; }
fail() {
  echo "failed: $*" >&2
  if [[ -f ${BONSAIAI_LOG:-} ]]; then
    tail -n 30 "$BONSAIAI_LOG" >&2
  fi
  exit 1
}

# bonsaiaid on a socket and with a log of its own, not the user's
tmp=$(mktemp -d)
trap 'bonsaiai service stop > /dev/null 2>&1 || true; rm -rf "$tmp"' EXIT
export BONSAIAI_DAEMON_SOCKET=$tmp/run/bonsaiaid.sock XDG_STATE_HOME=$tmp/state
BONSAIAI_LOG=$tmp/state/bonsaiai/bonsaiaid.log
mkdir -m 700 "$tmp/run"

# waits up to 30 seconds for the bonsaiaid of pid to have exited
exited() {
  for _ in $(seq 60); do
    if ! kill -0 "$1" 2> /dev/null; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

supervisor_pid() {
  bonsaiai service status 2> /dev/null | sed -n 's/^running: pid \([0-9]*\),.*/\1/p' || true
}

echo "== .deb: $deb"
sudo apt-get install -y -q "$deb" > /dev/null
for c in "${commands[@]}"; do
  [[ $(command -v "$c") == /usr/bin/$c ]] || fail "$c is not /usr/bin/$c"
done
ok "the commands in /usr/bin"
for c in "${commands[@]}"; do
  "$c" --help > /dev/null || fail "$c --help"
done
ok "the commands run"
[[ -f /usr/share/doc/bonsaiai/copyright && -d /usr/share/doc/bonsaiai/licenses ]] || fail "the licenses"
ok "the licenses in /usr/share/doc/bonsaiai"

bonsaiai service start
pid=$(supervisor_pid)
[[ -n $pid ]] || fail "bonsaiaid does not run after bonsaiai service start"
grep -q "started by bonsaiai service start" "$BONSAIAI_LOG" || fail "bonsaiaid's log"
ok "bonsaiaid started in the background (pid $pid)"

# an upgrade: the package's files renamed over those that run
sudo apt-get install -y -q --reinstall "$deb" > /dev/null
exited "$pid" || fail "bonsaiaid (pid $pid) still runs after the package was installed again"
grep -q "has been replaced or removed" "$BONSAIAI_LOG" || fail "bonsaiaid's log has no replacement"
ok "bonsaiaid exited for the package installed again"

# a command starts the new one
bonsaiai service start > /dev/null
pid=$(supervisor_pid)
[[ -n $pid ]] || fail "bonsaiaid does not run after the upgrade"
ok "bonsaiaid started again (pid $pid)"

sudo apt-get remove -y -q bonsaiai > /dev/null
exited "$pid" || fail "bonsaiaid (pid $pid) still runs after the package was removed"
ok "bonsaiaid exited for the package removed"
left=$(dpkg -L bonsaiai 2> /dev/null || true)
[[ -z $left ]] || fail "dpkg still lists bonsaiai's files"
for c in "${commands[@]}"; do
  [[ ! -e /usr/bin/$c ]] || fail "/usr/bin/$c is left"
done
[[ ! -e /usr/share/doc/bonsaiai ]] || fail "/usr/share/doc/bonsaiai is left"
ok "nothing of the .deb is left"

echo "== .rpm: $rpm"
docker run --rm -v "$rpm:/tmp/bonsaiai.rpm:ro" fedora:latest bash -euo pipefail -c '
  dnf install -y -q /tmp/bonsaiai.rpm > /dev/null
  for c in '"${commands[*]}"'; do
    [[ -x /usr/bin/$c ]] || { echo "failed: no /usr/bin/$c" >&2; exit 1; }
    "$c" --help > /dev/null
  done
  [[ -f /usr/share/licenses/bonsaiai/LICENSE ]] || { echo "failed: no license" >&2; exit 1; }
  echo "ok: installed with dnf, the commands run"
  dnf remove -y -q bonsaiai > /dev/null
  if rpm -q bonsaiai > /dev/null; then
    echo "failed: rpm still has bonsaiai" >&2
    exit 1
  fi
  for p in /usr/bin/bonsaiai /usr/bin/bonsaiaid /usr/share/doc/bonsaiai /usr/share/licenses/bonsaiai; do
    if [[ -e $p ]]; then
      echo "failed: $p is left:" >&2
      find "$p" | head -20 >&2
      exit 1
    fi
  done
  echo "ok: nothing of the .rpm is left"
'
