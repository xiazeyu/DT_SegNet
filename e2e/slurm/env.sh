# Sourced by every job. Set before `sbatch` (sbatch passes your environment to the job):
#   DTSEG_REPO  path of this repository checkout (required)
#   ROOT        work dir for pretrained weights, runs and logs (default: the directory you submit from)
# Expected in $ROOT/pretrained: yolov5l6.pt (YOLOv5 v6.x release), mit_b1.pdparams (PaddleSeg MiT-B1
# ImageNet weights) and, for the original-split runs, detection.pt (DT-SegNet release).
: "${DTSEG_REPO:?export DTSEG_REPO=/path/to/DT_SegNet before sbatch}"
export ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
export E2E=$DTSEG_REPO/e2e
export YOLOv5_AUTOINSTALL=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # the vendored YOLOv5 (2022) unpickles full models
export PYTHONUNBUFFERED=1
command -v uv >/dev/null || module load uv
PY="uv run --project $E2E --frozen python"
IMAGENET=$ROOT/pretrained/mit_b1.pdparams
# uv-managed Python does not see the RHEL CA store; YOLOv5 downloads a font on first run
[ -f /etc/pki/tls/certs/ca-bundle.crt ] && export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
