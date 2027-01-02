#!/bin/sh
# Start (or recreate) the DeepSeek-V4.1/GLM engine container on 4x MI50 (strata-dsv41 behind the server).
# It takes every GPU, so it does not start beside the Qwen or the GLM-5 container.
# API: http://<server>:8095/v1 (OpenAI) and /v1/messages (Anthropic); the key comes from the config (/data/config/dsv41.json,
# docs/GLM5.md - same shape as glm5.json, "engine": "strata-dsv41"; add "--kv-ssd SPEC" to its engine args to keep the
# conversation slots on an NVMe/O_DIRECT store - the image must then be built with --build-arg STRATA_ENABLE_MFLASHKV=ON,
# the container runs with STRATA_DS4_SLOT_KEEP=1 (the engine refuses --kv-ssd without it), and for the mflashkv:
# transport the raw endpoint is given through MFLASHKV_TARGET_DEV=/dev/mflashkv_target: RawLocal issues its ioctls on
# /dev/mflashkv_target (not on /dev/nvme1n1) and needs CAP_SYS_RAWIO, which this script adds only when that variable
# is set - a plain "file:" store passes no device and needs no SYS_RAWIO).
# Back to Qwen: docker stop strata-dsv41 && ~/strata-deploy/run.sh
# IPC_LOCK + memlock: the locked KV rings and staging, like the GLM-5 container's; SYS_ADMIN: --ram-stripe reads
# the frames of its pages from /proc/self/pagemap (docs/GLM5.md).
# HSA_ENABLE_SDMA=1: --prompt-ring's copies go on the copy engines, beside the kernels.
set -e
NAME="${STRATA_CONTAINER:-strata-dsv41}"
IMAGE="${IMAGE:-strata-gfx906:0.2.47-mi50-dsv41-perf16e}"
CFG="${DSV41_CONFIG:-/data/config/dsv41.json}"
RENDER_GID="$(getent group render | cut -d: -f3)"   # (the host's render group, the way run.sh passes it)
for other in strata-mi50 strata-split strata-glm5 strata-dsv41 strata-qwen4; do
  [ "$other" = "$NAME" ] && continue   # (a renamed STRATA_CONTAINER still checks the default container beside it)
  if [ "$(docker inspect -f '{{.State.Running}}' "$other" 2>/dev/null)" = "true" ]; then
    echo "$other is running: stop it first (docker stop $other)" >&2
    exit 1
  fi
done
# Check the local build before replacing any existing service.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Missing $IMAGE. Build deploy/mi50/Dockerfile.dsv41-perf first or set IMAGE to an installed tag." >&2
  exit 1
fi
# QUIT drains pending conversation snapshots and saves the expert profile.
# Give the existing container its shutdown window even on a manual restart.
if docker container inspect "$NAME" >/dev/null 2>&1; then
  docker stop -t 60 "$NAME" >/dev/null
  docker rm "$NAME" >/dev/null
fi
i=0; while docker inspect "$NAME" >/dev/null 2>&1 && [ $i -lt 60 ]; do sleep 1; i=$((i+1)); done   # removal can lag
# The host opts in by mounting a dedicated 1040 MiB tmpfs. GNU stat
# examines the final component without following a symbolic link.
egwarm=/run/strata-mi50-egwarm17
egwarm_ready() {
  [ "$(LC_ALL=C stat -c '%F:%u:%g:%a' /run 2>/dev/null)" = directory:0:0:755 ] || return 1
  [ "$(LC_ALL=C stat -c '%F:%u:%g:%a' "$egwarm" 2>/dev/null)" = directory:0:0:700 ] || return 1
  awk -v path="$egwarm" '
    function has(opts, key) { return index("," opts ",", "," key ",") != 0 }
    index($5, path "/") == 1 { nested++ }
    $5 == path {
      mounts++
      for (i = 7; i <= NF && $i != "-"; i++) {}
      ok = ($4 == "/" && $(i+1) == "tmpfs" &&
            has($6, "rw") && has($6, "nosuid") && has($6, "nodev") && has($6, "noexec") &&
            has($(i+3), "rw") && has($(i+3), "noswap") && has($(i+3), "size=1064960k"))
    }
    END { exit !(mounts == 1 && !nested && ok) }
  ' /proc/self/mountinfo
}
set --
if egwarm_ready; then
  # The short bind syntax lets Docker recreate an absent source after reboot.
  # The engine checks ownership, mode, tmpfs and noswap again before writing.
  set -- -v "$egwarm:/run/strata-egwarm:rw"
fi
docker run -d --name "$NAME" --restart unless-stopped --stop-timeout 60 \
  --device=/dev/kfd --device=/dev/dri --group-add video ${RENDER_GID:+--group-add=$RENDER_GID} \
  --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined \
  --cap-add SYS_ADMIN --cap-add IPC_LOCK \
  --tmpfs /root/.cache/comgr:rw,nosuid,nodev,size=128m,mode=0700 "$@" \
  -p 8095:8080 \
  -v "$HOME/strata-data:/data" \
  -e GLM5_CONFIG="$CFG" \
  -e HSA_ENABLE_SDMA=1 -e HSA_FORCE_FINE_GRAIN_PCIE=1 -e GPU_MAX_HW_QUEUES=8 \
  ${MFLASHKV_TARGET_DEV:+--device=$MFLASHKV_TARGET_DEV --cap-add SYS_RAWIO} \
  ${STRATA_EXTRA_ENV:-} \
  "$IMAGE"
echo "started $NAME ($IMAGE, config $CFG); logs: docker logs -f $NAME"
