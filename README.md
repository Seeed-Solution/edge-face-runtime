# edge-face-runtime

[中文](README.zh-CN.md)

Analyses faces from an RTSP camera on an edge AI box and publishes the result over MQTT. One image runs in one of two modes:

| Mode | Output | Solution |
|---|---|---|
| `attributes` | Face boxes with estimated age group, gender and race; optional blurring of faces in the preview | [reCamera Face Analysis](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_face_analysis) |
| `drowsiness` | Eye closure, yawning, nodding and distraction alerts for one person | [reCamera Drowsiness Detection](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_drowsiness_detection) |

| Device | Image |
|---|---|
| Rockchip RK3576 / RK3588 | `sensecraft-missionpack.seeed.cn/solution/edge-face-rknn:0.2.0` |
| NVIDIA Jetson Orin (JetPack 6) | `sensecraft-missionpack.seeed.cn/solution/edge-face-trt:0.2.0` |

Tag `0.2.0` contains the same application files as both images. Both images are ARM64 only.

The output is a statistical estimate, not an identity check. Drowsiness alerts are an aid and not a certified safety system.

## Run

On the board, with Docker Compose installed:

```bash
./run.sh                      # detect the board, attributes mode
./run.sh auto drowsiness      # detect the board, drowsiness mode
./run.sh rk3588 drowsiness    # or name it: rk3576, rk3588, j30, j40
```

The first run creates `boards/<board>/config/config.<mode>.json` from the example and stops. Set `source.uri` to your camera and run it again: it downloads the models, checks their SHA-256, prepares the vendor runtime and starts the containers. On Jetson it also builds the TensorRT engines, which can take several minutes. Then open `http://127.0.0.1:8080` on the board; set `HTTP_BIND_HOST=0.0.0.0` to reach it from the network.

`project.yaml` lists every device, its image and what has been verified on it, and the URL, SHA-256 and license of every model file. Full device names look like `recomputer_rk3588`; `rk3588` is short for it. `j30` and `j40` are the Orin Nano and Orin NX modules and share `boards/jetson_orin/`. reCamera Pro and reCamera 2002 run their own packages; the file gives the repository, directory and commit of their source.

## Configuration

The container is started with `--mode attributes` or `--mode drowsiness`, and `--config` pointing at one JSON file. Example for `drowsiness`:

```json
{
  "device_name": "rk-dms",
  "source": { "stream_id": "cam1", "uri": "rtsp://<user>:<password>@<camera-ip>:554/<path>", "fps": 5 },
  "model": {
    "accelerator": "rknn",
    "yunet_path": "/models/yunet_face_640.rk3588.fp16.rknn",
    "facemesh_path": "/models/facemesh_468_192.rk3588.fp16.rknn",
    "headpose_path": "/models/sixdrepnet_224.rk3588.fp16.rknn",
    "drowsiness_thresholds": { "ear_threshold": 0.21, "mar_threshold": 0.65 }
  },
  "mqtt": { "enabled": true, "host": "mosquitto", "port": 1883, "topic": "rk-dms/drowsiness/cam1/results" },
  "http": { "port": 8080 }
}
```

- `accelerator`: `rknn`, `tensorrt`, or `onnx` (CPU, for testing; needs `onnxruntime`, which is not in the images).
- `attributes` mode uses `yunet_path` and `fairface_path`, and accepts `max_faces`, `min_face_px` and `privacy_blur`.
- `headpose_path` is optional. Leave it empty to run without the head pose model: eye closure, PERCLOS and yawning alerts still work, while nodding and distraction alerts are off.
- `source.decoder`: `auto` (default), `gstreamer_mpp` or `cv2_ffmpeg`. `auto` decodes RTSP H.264/H.265 on the Rockchip video hardware and uses the CPU when that is not possible. On Jetson, decoding runs on the CPU.
- `source.transport`: `tcp` (default) or `udp`.

HTTP endpoints on port 8080: `/healthz`, `/events`, `/snapshot.jpg`, `/preview.mjpg`. They have no authentication, so keep the port on a trusted network.

`/healthz` reports the video input under `video`: the decoder in use, `fallback_reason` when it is not the hardware decoder, `connected`, `resolution` and `reconnects`. While the camera is unreachable, no results are published.

## What the host provides

Vendor runtimes are mounted from the board and are not part of the images.

- **RK3576 / RK3588**: `/usr/lib/librknnrt.so` (2.3.x) and the `rknnlite` Python package for Python 3.11, mounted at `/rknnsite`. Hardware video decode uses `/dev/mpp_service` and `/dev/dma_heap`; `run.sh` passes them when the board has them, and the decoder library is part of the image.
- **Jetson Orin**: CUDA, TensorRT 10.3 and its Python bindings from JetPack 6.

## Models

| File | Mode | Upstream |
|---|---|---|
| `yunet_face_640` | both | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT |
| `fairface_r34_224` | `attributes` | [FairFace](https://github.com/dchen236/FairFace), see NOTICE |
| `facemesh_468_192` | `drowsiness` | [MediaPipe](https://github.com/google-ai-edge/mediapipe), Apache-2.0 |
| `sixdrepnet_224` | `drowsiness`, optional | [6DRepNet](https://github.com/thohemp/6DRepNet), see NOTICE |

Download from `https://sensecraft-statics.seeed.cc/solution-app/edge_face_dms/models/<file>`. Rockchip files end in `.<soc>.fp16.rknn`, where `<soc>` is `rk3576` or `rk3588`. For Jetson, download the `.onnx` files and build engines on the device with `trtexec --fp16`.

The Apache-2.0 licence of this repository does not cover the models. Read [NOTICE](NOTICE) before using the FairFace and 6DRepNet models: it lists the terms their authors state and the terms of the training data.

## Build

```bash
docker build --platform linux/arm64 -f docker/Dockerfile.rknn -t edge-face-rknn:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-face-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
docker build --platform linux/arm64 -f docker/Dockerfile.trt -t edge-face-trt:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-face-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
```

The repository and commit are written to the image labels. The published images predate this and do not have them.

## Test

Runs on any CPU, without a model or an accelerator:

```bash
uv run --no-project --python 3.11 --with pytest --with numpy==1.26.4 \
  --with opencv-python-headless==4.10.0.84 --with paho-mqtt==2.1.0 \
  --with "retail-vision @ https://github.com/Seeed-Solution/retail-vision/archive/7b672874e9df779b71cddb0f73ff6f9339ee2bd4.tar.gz" \
  python -m pytest tests
```

## License

Source code: Apache-2.0, see [LICENSE](LICENSE). Models: see [NOTICE](NOTICE).
