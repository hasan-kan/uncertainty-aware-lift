# Sourced by both jobs.
cd "${SLURM_SUBMIT_DIR:?}"
export TORCH_HOME="$PWD/torch-cache" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$PWD/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
py="$PWD/env/bin/python"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
"$py" b3_common.py
eval "$("$py" -c 'import b3_common as c; [print(f"export {k}={v}") for k, v in c.renderer_env().items()]')"
