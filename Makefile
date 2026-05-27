# Change these variables to match your setup.
REMOTE_HOST ?= your-remote-host
REMOTE_DIR ?= /path/to/SWE-BENCH-FORK
LOCAL_DIR ?= ../

push:
	rsync --exclude='logs' -avz ./ $(REMOTE_HOST):$(REMOTE_DIR)

pull:
	rsync -avz --exclude='*.egg-info' --exclude='.venv' --exclude='__pycache__' $(REMOTE_HOST):$(REMOTE_DIR) $(LOCAL_DIR)
