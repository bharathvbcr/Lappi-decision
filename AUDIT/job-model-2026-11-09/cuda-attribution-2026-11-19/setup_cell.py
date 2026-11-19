%%bash
set -o pipefail
mkdir -p /content/repo && tar -xf /content/j5-code.tar -C /content/repo && sha256sum /content/j5-code.tar && nvidia-smi --query-gpu=name,memory.total --format=csv && bash /content/repo/tools/j5_colab_setup.sh /content/j5-venv > /content/setup.log 2>&1; echo SETUP_RC=$?; tail -40 /content/setup.log
