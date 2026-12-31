#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for python in python3.15 python3 python; do
  if command -v "$python" >/dev/null 2>&1 && "$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3,15) else 1)' >/dev/null 2>&1; then
    exec "$python" "$ROOT/scripts/bootstrap_gui.py" "$@"
  fi
done
printf '%s\n' 'Neuraflux requires Python 3.15 or newer; install Python and its matching Tk binding, then try again.' >&2
exit 2
