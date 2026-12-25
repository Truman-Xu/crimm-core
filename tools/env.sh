# Development shell: source tools/env.sh
unset CONDA_PREFIX
export VIRTUAL_ENV=${CRIMM_CORE_VENV:-$HOME/pdb-survey/venv}
export PATH=$VIRTUAL_ENV/bin:$PATH
