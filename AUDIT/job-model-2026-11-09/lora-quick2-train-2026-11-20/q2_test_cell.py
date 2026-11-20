%%bash
cd /content/repo
uv pip install --python /content/j5-venv/bin/python -q pytest hypothesis > /content/pytest-install.log 2>&1; echo INSTALL_RC=$?
/content/j5-venv/bin/python -m pytest -q -o addopts= python/tests/test_job_lora_run.py > /content/q2-tests-vm.log 2>&1; echo TEST_RC=$?; tail -30 /content/q2-tests-vm.log
