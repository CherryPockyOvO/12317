# Local Web Layout

- `server/`: FastAPI relay server and browser UI assets.
- `pc_decoder/`: PC-side HMS listener, model code, checkpoint, and decode tools.
- `pc_decoder/decoders/`: active HMS decoder entrypoints used by `pc_client_hyper.py`.
- `pc_decoder/deploy_rk3588_fp16/`: compatibility wrappers for older decoder paths.
- `files/`: runtime source, pending payload, restored result, and batch metadata storage.
- `start_workbench.py`: starts the local web server and PC decode listener together.
- `cloud_server/`: compatibility wrapper for old `cloud_server/main.py` commands.
- `compressai/`: compatibility wrapper for old `compressai/pc_client_hyper.py` commands.
