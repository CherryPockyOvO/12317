RK3588 Hyper Compression Workbench
=================================

This workspace is now hyper-only. The old detail/CNZ board worker and local
detail decoder have been removed from this merged project.

Directory layout
----------------

- local_web/
  - server/: FastAPI web relay and browser UI.
  - pc_decoder/: PC hyper decode listener, model code, best.pt, and decode tools.
  - pc_decoder/decoders/: active HMS decoder entrypoints used by pc_client_hyper.py.
  - pc_decoder/deploy_rk3588_fp16/: compatibility wrappers for older decoder paths.
  - cloud_server/ and compressai/: compatibility entrypoints for old commands.
  - files/source/: retained source images.
  - files/pending/: HMS packages waiting for successful PC decode.
  - files/restored/: retained decoded images.
- board_hyper/
  - rk3588_hyper_client.py and board/: hyper worker and C++ RKNN compressor source.

Runtime output, build caches, __pycache__, and the old detail folders are not
kept in this merged project.


Start local workbench
---------------------

Open PowerShell:

cd C:\Users\ZgZhi\Desktop\work\rk3588_workbench\local_web
D:\Z-Anaconda3\envs\lemon\python.exe .\start_workbench.py

Enter the board SSH password when prompted. For the NPU sudo password, press
Enter if it is the same as the SSH password.

Open:

http://127.0.0.1:8000

Board Monitor provides three independent controls:

- Update uploads the current Python/C++ board sources and runs an incremental CMake build without stopping the worker.
- Restart restarts the installed worker and persistent compressor.
- Stop stops the complete worker process tree.


Manual PC hyper decode listener
-------------------------------

Normally start_workbench.py already starts this. Use this only if you start the
web server manually:

cd C:\Users\ZgZhi\Desktop\work\rk3588_workbench\local_web\pc_decoder
D:\Z-Anaconda3\envs\lemon\python.exe .\pc_client_hyper.py


NPU scheduling
--------------

Default hyper scheduling:

- core masks: 0,1,2
- workers per core: 4
- queue depth: 120
- tile overlap: 4
- crop workers: 6
- entropy workers: 8
- entropy zlib level: 6
- entropy effort: balanced
- y entropy: sigma-conditioned Gaussian rANS
- z symbol packing: auto-pick smallest of zigzag-varint/int8/int16/int32
- pipeline: crop threads feed NPU inference threads, which feed independent CPU entropy threads
- inter-image pipeline: one background thread claims and downloads the next image while the current image uses the NPU
- packaging pipeline: level-3 tar.gz packaging and upload run behind the next image's NPU work
- persistent compressor: 12 RKNN contexts are initialized once and reused across images
- image workers: 2, so the next image takes over the NPU while the previous image finishes CPU entropy work
- next-image OpenCV decode and tile setup finish before it waits for the NPU handoff

If the board becomes unstable or gets SIGKILL, lower it:

--workers-per-core 1 --queue-depth 8

Fixed three-core high-utilization command:

--core-masks 0,1,2 --workers-per-core 4 --queue-depth 128 --tile-overlap 4 --crop-workers 4 --entropy-workers 6 --y-entropy gaussian-rans --zlib-level 6 --entropy-effort balanced --package-gzip-level 3 --upload-workers 1 --max-pending-uploads 4

`gaussian-rans` uses the RKNN `scales_y` output to build blockwise conditional
Gaussian probability tables for `y_symbols`. The smaller `z_symbols` stream
continues to use integer packing plus zlib. Use `--y-entropy zlib` to generate
the previous HMS y stream; the PC decoder accepts both formats.

The Logs tab tails rk3588_worker.log over SSH and shows per-tile
stage timing such as crop_ms, pre_ms, rknn_ms, copy_ms, encode_ms, and total_ms.
The Stop Worker button terminates the board worker process recorded in
rk3588_worker.pid and marks active compression tasks as errors.

The Current tab supports stopping one PC decode without stopping other tasks.
Its pending HMS package is retained. The History tab reads restored images from
local_web/files/restored and also shows legacy images already present in
pc_decoder/pc_hyper_work_dir/*_output and legacy
compressai/pc_hyper_work_dir/*_output.


Runtime storage cleanup
-----------------------

Source and restored images are retained. An HMS package stays in files/pending
until its restored image is uploaded successfully; failed or stopped decodes
keep the package. PC download, extraction, decoder config, and intermediate
output use a system temporary directory and are removed after each task.
