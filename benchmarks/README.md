## Profiling DeepStream on Docker

0. if you have not already done so, generate an api token after
logging in to `https://org.ngc.nvidia.com/setup`

1. login with nvidia token

`$ docker login nvcr.io`

```
Username: $oauthtoken
Password:  $YOUR_API_TOKEN
```

2. pull docker container

`$ docker pull nvcr.io/nvidia/deepstream:7.1-triton-multiarch`

3. run docker container

```
$ docker run --gpus all -it --rm --network=host \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

Note: after customizing the container, it will run as

```
docker run --gpus all -it --rm --network=host deepstream-7.1-custom
```

4. list TensorRT engines

`$ find /opt/nvidia/deepstream -name "*.engine"`

5. edit config file

`$ vi /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/source1_file_dec_infer_resnet_int8.txt`

a) set engine file:

`model-engine-file=/opt/nvidia/deepstream/deepstream-7.1/samples/models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b1_gpu0_int8.engine`

b) set loop to true

c) add this section for profiling

```
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5
```

6. run pipeline

`$ deepstream-app -c /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/source1_file_dec_infer_resnet_int8.txt`


6. optional : commit changes

```
docker ps
docker commit $CONTAINER_ID deepstream-7.1-custom
docker run --gpus all -it --rm --network=host deepstream-7.1-custom
```

## Engine parity

`engine_parity.py` runs `data/people.mp4` through one detector per
`engine=model` pair and prints a markdown table of frames per second, mean
detections per frame, mean score, and the fraction of the pytorch run's boxes
matched at IoU 0.5 on the same pts. Frames per second leave out the model load
and the first 10 frames, and include the decode. `engine=model@device` runs
that pair on its own device, for example `onnx=yolo11m-384x640.onnx@tensorrt`.
A pair that fails to load or run is skipped. To add an engine, pass another `engine=model` pair: every
engine but `pytorch` runs through `mp_objectdetector engine-name=<engine>`,
so it needs a model file that engine can load, with the path taken relative to
the repository root.

```
python benchmarks/engine_parity.py --frames 100 --device cuda pytorch=yolo11m onnx=yolo11m-384x640.onnx
```

## CUDA video pipeline

The GStreamer pipeline decodes `data/people.mp4` with NVDEC, converts NV12 to
RGBA, runs PyTorch YOLO11n, blurs person detections, converts back to NV12, and
encodes H.264 with NVENC. All 341 input frames at 1920×1080 and 25 fps were
encoded. The test used an RTX 3060 Laptop GPU with NVIDIA driver 620.73.04,
GStreamer 1.28.9, gst-python 1.28, Python 3.11, PyTorch 2.13.0+cu130, and
Ultralytics 8.4.175.

| Run | Process wall time | PLAYING to EOS | Encoded frames |
| --- | ---: | ---: | ---: |
| 1 | 9.74 s | 5.71 s | 341 |
| 2 | 9.61 s | 5.73 s | 341 |
| 3 | 9.31 s | 5.51 s | 341 |

Median end-to-end throughput was **35.5 fps**, including startup, model load,
preroll, and output to a temporary file. The three timed runs used no profiler.

### Negotiated video pads

Both pads on each row negotiated the stated format and memory domain. The
filesrc feeds MP4 container bytes to the demuxer.

| Source pad | Sink pad | Format | Memory |
| --- | --- | --- | --- |
| `qtdemux.video_0` | `h264parse.sink` | H.264 AVC access units | System |
| `h264parse.src` | `decoder.sink` | H.264 AVC access units | System |
| `decoder.src` | `capsfilter0.sink` | NV12 | CUDA |
| `capsfilter0.src` | `to_rgba.sink` | NV12 | CUDA |
| `to_rgba.src` | `capsfilter1.sink` | RGBA | CUDA |
| `capsfilter1.src` | `detector.sink` | RGBA | CUDA |
| `detector.src` | `anonymizer.sink` | RGBA | CUDA |
| `anonymizer.src` | `to_nv12.sink` | RGBA | CUDA |
| `to_nv12.src` | `capsfilter2.sink` | NV12 | CUDA |
| `capsfilter2.src` | `encoder.sink` | NV12 | CUDA |
| `encoder.src` | `capsfilter3.sink` | H.264 byte-stream access units | System |
| `capsfilter3.src` | `filesink.sink` | H.264 byte-stream access units | System |

### Transfers and synchronization

A separate Nsight Systems 2025.6.3 CUDA trace showed **zero raw video frame
uploads and zero raw video frame downloads**. The hardware regression also
observed zero host maps of CUDA frame memory. The CUDA copy totals include
model initialization, inference data, and device copies. The 83 host-to-device
copies larger than 4 KiB occurred before frame-sized device copies began. The
largest device-to-host copy was 936 bytes.

| CUDA copy direction | Operations | Bytes |
| --- | ---: | ---: |
| Host to device | 855 | 10,637,104 |
| Device to host | 2,055 | 255,760 |
| Device to device | 1,707 | 1,070,188,208 |

| Observed CUDA API | Calls |
| --- | ---: |
| `cudaStreamSynchronize` | 2,910 |
| `cuStreamSynchronize` | 91 |
| `cuEventSynchronize` | 336 |
| `cuCtxSynchronize` | 2 |
| `cuStreamWaitEvent` | 682 |

These counts cover the full profiled process and group calls by API name.
`cuStreamWaitEvent` queues a GPU dependency. The synchronize calls wait on the
host. [Nsight Systems CUDA tracing](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

### Reproduce

Run from the Modelpipe checkout with compatible gst-python bindings, the
GStreamer CUDA elements, the `yolo` extra, and `yolo11n.pt` in the checkout.

```bash
work=$(mktemp -d)
pipeline=(
  filesrc location=data/people.mp4 '!' qtdemux '!' h264parse '!' nvh264dec name=decoder
  '!' 'video/x-raw(memory:CUDAMemory),format=NV12' '!' cudaconvert name=to_rgba
  '!' 'video/x-raw(memory:CUDAMemory),format=RGBA'
  '!' mp_yolo name=detector model-name=yolo11n engine-name=pytorch device=cuda
  '!' mp_anonymize name=anonymizer mode=blur labels=person box-expansion=0.1 edge-fade=8
  '!' cudaconvert name=to_nv12 '!' 'video/x-raw(memory:CUDAMemory),format=NV12'
  '!' nvh264enc name=encoder bitrate=4000 gop-size=50 bframes=0
  '!' 'video/x-h264,stream-format=byte-stream,alignment=au'
  '!' filesink "location=$work/anonymized.h264" sync=false
)
export MP_BACKEND=gst
/usr/bin/time -f 'Process wall seconds %e' python mp-launch.py -v "${pipeline[@]}"
ffprobe -v error -count_frames -select_streams v \
  -show_entries stream=nb_read_frames "$work/anonymized.h264"
nsys profile --trace=cuda --cuda-trace-all-apis=true --sample=none --cpuctxsw=none \
  --export=sqlite --output="$work/cuda-video" python mp-launch.py -v "${pipeline[@]}"
nsys stats --report cuda_api_sum,cuda_gpu_mem_size_sum "$work/cuda-video.nsys-rep"
MODELPIPE_TEST_CUDA_PIPELINE=1 python -m pytest -q tests/test_cuda_video_pipeline.py
```

The regression checks the negotiated caps and actual memory on every raw stage
and counts host maps at the GStreamer CUDA allocator. Its control deliberately
reads a CUDA buffer on the host to verify that the observer detects the map.
