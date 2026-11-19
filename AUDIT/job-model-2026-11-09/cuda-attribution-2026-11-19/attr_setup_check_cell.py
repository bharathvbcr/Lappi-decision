%%bash
tail -15 /content/setup.log
/content/j5-venv/bin/python -c "import torch, fla, causal_conv1d, transformers; print('ENV_OK', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))" 2>&1 | tail -3
