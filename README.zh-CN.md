# edge-face-runtime

[English](README.md)

在边缘 AI 盒子上分析 RTSP 摄像头画面里的人脸，结果通过 MQTT 发布。同一个镜像有两种运行模式：

| 模式 | 输出 | 对应方案 |
|---|---|---|
| `attributes` | 人脸框，以及估计的年龄段、性别和种族；可在预览里模糊人脸 | [reCamera 人脸分析](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_face_analysis) |
| `drowsiness` | 单人的闭眼、打哈欠、点头和分心告警 | [reCamera 困倦检测](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_drowsiness_detection) |

| 设备 | 镜像 |
|---|---|
| Rockchip RK3576 / RK3588 | `sensecraft-missionpack.seeed.cn/solution/edge-face-rknn:0.2.0` |
| NVIDIA Jetson Orin（JetPack 6） | `sensecraft-missionpack.seeed.cn/solution/edge-face-trt:0.2.0` |

tag `0.2.0` 的应用文件与这两个镜像一致。两个镜像都只有 ARM64 版本。

输出是统计估计，不能用来确认身份。困倦告警只起辅助作用，不是经过认证的安全系统。

## 运行

在板子上安装 Docker Compose 后执行：

```bash
./run.sh                      # 自动识别设备，attributes 模式
./run.sh auto drowsiness      # 自动识别设备，drowsiness 模式
./run.sh rk3588 drowsiness    # 或指定设备：rk3576、rk3588、j30、j40
```

第一次运行会从样例生成 `boards/<目录>/config/config.<模式>.json` 然后停下。把 `source.uri` 改成你的摄像头地址，再运行一次：脚本会下载模型、校验 SHA-256、准备厂商运行库并启动容器。Jetson 上还会生成 TensorRT engine，可能需要几分钟。之后在板子上打开 `http://127.0.0.1:8080`；需要从局域网访问时设置 `HTTP_BIND_HOST=0.0.0.0`。

`project.yaml` 列出每种设备、所用镜像、验证情况，以及每个模型文件的下载地址、SHA-256 和许可证。设备的完整名称是 `recomputer_rk3588` 这种形式，`rk3588` 是简写；`j30` 和 `j40` 分别是 Orin Nano 和 Orin NX 模组，共用 `boards/jetson_orin/`。reCamera Pro 和 reCamera 2002 运行各自的安装包，文件里写明了源码仓库、目录和提交号。

## 配置

容器启动时用 `--mode attributes` 或 `--mode drowsiness` 选择模式，用 `--config` 指定一个 JSON 文件。`drowsiness` 示例：

```json
{
  "device_name": "rk-dms",
  "source": { "stream_id": "cam1", "uri": "rtsp://<用户名>:<密码>@<摄像头IP>:554/<路径>", "fps": 5 },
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

- `accelerator`：`rknn`、`tensorrt` 或 `onnx`（CPU，测试用；需要 `onnxruntime`，镜像里没有）。
- `attributes` 模式使用 `yunet_path` 和 `fairface_path`，可设置 `max_faces`、`min_face_px` 和 `privacy_blur`。
- `headpose_path` 可以留空，留空就不加载头部姿态模型：闭眼、PERCLOS 和打哈欠告警照常工作，点头和分心告警关闭。
- `source.decoder`：`auto`（默认）、`gstreamer_mpp` 或 `cv2_ffmpeg`。`auto` 用 Rockchip 视频硬件解码 RTSP 的 H.264/H.265，不可用时改用 CPU。Jetson 上用 CPU 解码。
- `source.transport`：`tcp`（默认）或 `udp`。

8080 端口的 HTTP 接口：`/healthz`、`/events`、`/snapshot.jpg`、`/preview.mjpg`。这些接口没有鉴权，请只在可信网络内开放。

`/healthz` 的 `video` 字段给出视频输入状态：当前解码器、没有用硬件解码时的原因 `fallback_reason`、`connected`、`resolution` 和 `reconnects`。摄像头断线期间不发布结果。

## 主机需要提供什么

厂商运行库从板子上挂载，不在镜像里。

- **RK3576 / RK3588**：`/usr/lib/librknnrt.so`（2.3.x），以及 Python 3.11 版的 `rknnlite` 包，挂载到 `/rknnsite`。硬件视频解码使用 `/dev/mpp_service` 和 `/dev/dma_heap`，板子上有这两个节点时由 `run.sh` 传入；解码库已在镜像内。
- **Jetson Orin**：JetPack 6 自带的 CUDA、TensorRT 10.3 及其 Python 绑定。

## 模型

| 文件 | 模式 | 上游 |
|---|---|---|
| `yunet_face_640` | 两种模式 | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，MIT |
| `fairface_r34_224` | `attributes` | [FairFace](https://github.com/dchen236/FairFace)，见 NOTICE |
| `facemesh_468_192` | `drowsiness` | [MediaPipe](https://github.com/google-ai-edge/mediapipe)，Apache-2.0 |
| `sixdrepnet_224` | `drowsiness`，可选 | [6DRepNet](https://github.com/thohemp/6DRepNet)，见 NOTICE |

下载地址：`https://sensecraft-statics.seeed.cc/solution-app/edge_face_dms/models/<文件名>`。Rockchip 文件以 `.<soc>.fp16.rknn` 结尾，`<soc>` 填 `rk3576` 或 `rk3588`。Jetson 下载 `.onnx` 文件，在设备上用 `trtexec --fp16` 生成 engine。

本仓库的 Apache-2.0 许可证不覆盖这些模型。使用 FairFace 和 6DRepNet 模型前请先读 [NOTICE](NOTICE)，里面列出了作者声明的条款和训练数据的使用条款。

## 构建

```bash
docker build --platform linux/arm64 -f docker/Dockerfile.rknn -t edge-face-rknn:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-face-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
docker build --platform linux/arm64 -f docker/Dockerfile.trt -t edge-face-trt:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-face-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
```

仓库地址和提交号会写进镜像 label。已发布的镜像早于这项改动，没有这两个 label。

## 测试

任意 CPU 都能跑，不需要模型和加速器：

```bash
uv run --no-project --python 3.11 --with pytest --with numpy==1.26.4 \
  --with opencv-python-headless==4.10.0.84 --with paho-mqtt==2.1.0 \
  --with "retail-vision @ https://github.com/Seeed-Solution/retail-vision/archive/7b672874e9df779b71cddb0f73ff6f9339ee2bd4.tar.gz" \
  python -m pytest tests
```

## 许可证

源码为 Apache-2.0，见 [LICENSE](LICENSE)。模型许可见 [NOTICE](NOTICE)。
