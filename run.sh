#!/bin/sh
# LocalAI backend entry point for the beellama backend.
#
# LocalAI's core executes this script with `--addr <host:port>` and the working
# directory set to the backend dir (the directory containing this script). The
# backend binary lives alongside this script, so we exec it directly, forwarding
# all arguments. It links libllama directly (no llama-server subprocess).

set -eu

CURDIR=$(cd "$(dirname "$0")" && pwd)

exec "$CURDIR"/beellama-shim "$@"
