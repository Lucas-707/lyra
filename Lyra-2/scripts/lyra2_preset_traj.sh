#!/bin/bash
# Submit lyra2_preset_traj_inference.py to SLURM (Delta H200).
#
# Usage (run from repo root):
#   scripts/lyra2_preset_traj.sh --input_image <path> [flags...]
#
# Example (apartment scene, 360-deg in-place rotation, 161 frames, DMD fast inference):
# scripts/lyra2_preset_traj.sh --input_image assets/my_samples/apartment.jpg --prompt "$(cat assets/my_samples/apartment_rotate.txt)" --trajectory rotate_spot --direction right --strength 360 --num_frames 321 --output_path outputs/preset_traj_apartment_rotate
#
# Example (car scene, full 360-deg horizontal orbit around the car, 321 frames, full-quality inference):
# scripts/lyra2_preset_traj.sh --input_image assets/my_samples/car.png --prompt "$(cat assets/my_samples/car_orbit.txt)" --trajectory orbit_horizontal --direction right --strength 6.283185 --orbit_radius_scale 1.5 --num_frames 321 --output_path outputs/preset_traj_car_orbit
# scripts/lyra2_preset_traj.sh --input_image assets/my_samples/car.png --prompt "$(cat assets/my_samples/car_orbit.txt)" --trajectory orbit_horizontal --direction right --strength 6.283185 --orbit_radius_scale 1.5 --num_frames 321 --output_path outputs/preset_traj_car_orbit --use_dmd

#
# Environment overrides (set before invoking):
#   ACCOUNT     default bgan-delta-gpu
#   PARTITION   default gpuH200x8
#   TIME        default 06:00:00
#   JOB_NAME    default lyra2_preset
#   CKPT_DIR    default /projects/bgan/yuwu3/huggingface/hub/models--nvidia--Lyra-2.0/snapshots/*/checkpoints/model

if [[ $# -lt 1 ]]; then
    cat <<EOF
Usage: scripts/lyra2_preset_traj.sh --input_image <path> [options]

Required:
  --input_image PATH        Single image or folder of images.

Common options (pass-through to the Python script):
  --prompt "TEXT"           Global prompt (overrides per-image captions).
  --prompt_dir DIR          Directory of <image_stem>.txt captions.
  --trajectory NAME         Preset trajectory (default: horizontal_zoom).
  --direction DIR           left|right|up|down (default: right).
  --strength FLOAT          Trajectory magnitude (default: 0.5).
  --num_frames INT          Frame count; must be 1+80k (default: 161).
  --use_dmd                 Enable DMD 4-step fast inference.
  --output_path DIR         Output directory (default: outputs/preset_traj).
  --checkpoint_dir PATH     Model checkpoint dir (default via \$CKPT_DIR).
  --resolution "H,W"        Default 480,832.
  --seed INT, --fps INT, --guidance FLOAT, --shift FLOAT, etc.

Any remaining flags are forwarded verbatim to the Python script. Run
'PYTHONPATH=. python -m lyra_2._src.inference.lyra2_preset_traj_inference --help'
for the full list.
EOF
    exit 1
fi

ORIG_ARGS=("$@")

# ── Self-submit to SLURM if not already inside a job ─────────────────────
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    HOSTNAME_S=$(hostname -s)
    # Delta login nodes are named dt-login*; keep a generic fallback for
    # other Delta hosts too.
    if [[ "${HOSTNAME_S}" == dt-* ]]; then
        ACCOUNT="${ACCOUNT:-bgan-delta-gpu}"
        PARTITION="${PARTITION:-gpuH200x8}"
        CPUS="${CPUS:-16}"
        MEM="${MEM:-256G}"
    else
        echo "Unknown cluster (hostname: ${HOSTNAME_S}). Set ACCOUNT and PARTITION env vars."
        exit 1
    fi
    TIME="${TIME:-02:00:00}"
    JOB_NAME="${JOB_NAME:-lyra2_preset}"
    mkdir -p logs/slurm
    exec sbatch \
        --account="${ACCOUNT}" \
        --job-name="${JOB_NAME}" \
        --partition="${PARTITION}" \
        --nodes=1 --ntasks=1 \
        --gpus-per-node=1 \
        --cpus-per-task="${CPUS}" \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output=logs/slurm/%x_%j.out \
        --error=logs/slurm/%x_%j.out \
        "$0" "${ORIG_ARGS[@]}"
fi

# ── Inside the SLURM allocation ──────────────────────────────────────────
set -euo pipefail

# conda's gcc activate script references SYS_SYSROOT, which is unbound and
# trips `set -u`; disable -u just for activation.
source "${HOME}/miniforge3/etc/profile.d/conda.sh"
set +u
conda activate lyra2
set -u

# LD_LIBRARY_PATH fix-up (mirrors INSTALL.md step 8)
SITE="${CONDA_PREFIX}/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${SITE}/torch/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

LOG_DIR="logs/lyra2_preset"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +"%m%d")
NEW_LOG="${LOG_DIR}/${TIMESTAMP}_preset_${SLURM_JOB_ID}.out"
DEFAULT_LOG="logs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
exec > "${NEW_LOG}" 2>&1

# ── Defaults that may be added if user did not supply them ───────────────
CKPT_DIR_DEFAULT="${CKPT_DIR:-/projects/bgan/yuwu3/huggingface/hub/models--nvidia--Lyra-2.0/snapshots/*/checkpoints/model}"
OUTPUT_DEFAULT="outputs/preset_traj"

# Inject defaults only when the user did not pass the flag.
args=("${ORIG_ARGS[@]}")
has_flag() {
    local flag="$1"
    for a in "${args[@]}"; do [[ "$a" == "$flag" ]] && return 0; done
    return 1
}
if ! has_flag --checkpoint_dir; then
    # Expand any shell glob (e.g. snapshots/*) in the default path.
    # shellcheck disable=SC2206
    ckpt_matches=( ${CKPT_DIR_DEFAULT} )
    if [[ ! -d "${ckpt_matches[0]}" ]]; then
        echo "ERROR: default --checkpoint_dir did not resolve to an existing directory:"
        echo "  pattern  : ${CKPT_DIR_DEFAULT}"
        echo "  resolved : ${ckpt_matches[0]}"
        echo "Set CKPT_DIR=<path> or pass --checkpoint_dir explicitly."
        exit 1
    fi
    args+=(--checkpoint_dir "${ckpt_matches[0]}")
fi
has_flag --output_path     || args+=(--output_path "${OUTPUT_DEFAULT}")
has_flag --experiment      || args+=(--experiment lyra2)

# Append SLURM job id as a subdirectory of --output_path so reruns don't clobber
# each other and outputs are easy to trace back to their job log.
for i in "${!args[@]}"; do
    if [[ "${args[$i]}" == "--output_path" ]]; then
        args[$((i+1))]="${args[$((i+1))]%/}/${SLURM_JOB_ID}"
        break
    fi
done

echo "============================================================"
echo "Job ID      : ${SLURM_JOB_ID}"
echo "Node        : $(hostname)"
echo "Partition   : ${SLURM_JOB_PARTITION:-?}"
echo "GPUs        : ${SLURM_GPUS_ON_NODE:-1}"
echo "Args        : ${args[*]}"
echo "Start time  : $(date)"
echo "============================================================"

PYTHONPATH=. python -m lyra_2._src.inference.lyra2_preset_traj_inference "${args[@]}"

echo ""
echo "============================================================"
echo "End time    : $(date)"
echo "============================================================"

[[ -f "${DEFAULT_LOG}" && ! -s "${DEFAULT_LOG}" ]] && rm -f "${DEFAULT_LOG}"
