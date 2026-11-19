%%bash
cd /content/repo
uv pip install --python /content/j5-venv/bin/python -q pytest hypothesis > /content/pytest-install.log 2>&1; echo INSTALL_RC=$?; tail -3 /content/pytest-install.log
/content/j5-venv/bin/python -m pytest -q -o addopts= python/tests/test_cuda_attribution_run.py > /content/attr-tests-vm.log 2>&1; echo TEST_RC=$?; tail -25 /content/attr-tests-vm.log
