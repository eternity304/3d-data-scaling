# Source in Bash before importing huggingface_hub. Leave HF_HOME and authentication alone.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Run source scripts/cluster-env.sh in the shell that will launch the work." >&2
    exit 2
fi

if [[ ${SCRATCH:-} != /* || ! -d $SCRATCH || ! -w $SCRATCH ]]; then
    echo "SCRATCH must point to an existing writable absolute directory." >&2
    return 1
fi

export GEOMETRY_ROOT="${SCRATCH%/}/3d-data-scaling"
export HF_HUB_CACHE="$GEOMETRY_ROOT/cache/huggingface/hub"
export HF_XET_CACHE="$GEOMETRY_ROOT/cache/huggingface/xet"
export HF_ASSETS_CACHE="$GEOMETRY_ROOT/cache/huggingface/assets"
export HF_DATASETS_CACHE="$GEOMETRY_ROOT/cache/huggingface/datasets"
export TORCH_HOME="$GEOMETRY_ROOT/cache/torch"

(
    umask 077
    mkdir -p -- "$GEOMETRY_ROOT"/{datasets,logs,runs,papers} \
        "$HF_HUB_CACHE" "$HF_XET_CACHE" "$HF_ASSETS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
) || return 1
