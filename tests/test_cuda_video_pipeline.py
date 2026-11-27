"""Hardware regression for the NVDEC-to-NVENC pipeline in benchmarks/README.md."""

import ctypes
import os
import sys
from pathlib import Path

import pytest

if os.environ.get("MODELPIPE_TEST_CUDA_PIPELINE") != "1":
    pytest.skip(
        "set MODELPIPE_TEST_CUDA_PIPELINE=1 on a CUDA host", allow_module_level=True
    )

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plugins" / "python"))

gi = pytest.importorskip("gi")
gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)

from anonymize import Anonymize  # noqa: E402
from backend.gst.cuda_memory import (  # noqa: E402
    GST_MAP_CUDA,
    GstMapInfo,
    GstMemory,
    is_cuda_buffer,
)
from yolo import YOLOTransform  # noqa: E402

FRAME_COUNT = 341
RAW_PADS = {
    "decoder": {"src": "NV12"},
    "to_rgba": {"sink": "NV12", "src": "RGBA"},
    "detector": {"sink": "RGBA", "src": "RGBA"},
    "anonymizer": {"sink": "RGBA", "src": "RGBA"},
    "to_nv12": {"sink": "RGBA", "src": "NV12"},
    "encoder": {"sink": "NV12"},
}
MAP = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
MAP_FULL = ctypes.CFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(GstMapInfo), ctypes.c_size_t
)


class CudaAllocatorMaps:
    """Count maps at GstAllocator, including calls made by native elements."""

    def __init__(self):
        self.slots = {}
        self.device_maps = 0
        self.host_maps = 0
        self.offsets = {
            field.get_name(): field.get_offset()
            for field in Gst.Allocator.__info__.get_fields()
        }

    def count(self, flags):
        if flags & GST_MAP_CUDA:
            self.device_maps += 1
        else:
            self.host_maps += 1

    def watch(self, buffer):
        memory = buffer.peek_memory(0)
        # PyGObject hashes a boxed GstMemory by its native pointer.
        address = GstMemory.from_address(hash(memory)).allocator
        if address in self.slots:
            return
        slot = ctypes.c_void_p.from_address(address + self.offsets["mem_map_full"])
        if slot.value:
            original = MAP_FULL(slot.value)

            @MAP_FULL
            def observe(memory, info, size):
                self.count(info.contents.flags)
                return original(memory, info, size)
        else:
            slot = ctypes.c_void_p.from_address(address + self.offsets["mem_map"])
            original = MAP(slot.value)

            @MAP
            def observe(memory, size, flags):
                self.count(flags)
                return original(memory, size, flags)

        # Keep the allocator and callback alive until the pipeline has stopped.
        self.slots[address] = (memory.allocator, slot, slot.value, observe)
        slot.value = ctypes.cast(observe, ctypes.c_void_p).value

    def restore(self):
        for _, slot, original, _ in self.slots.values():
            slot.value = original
        self.slots.clear()


def run_to_eos(pipeline, maps):
    try:
        pipeline.set_state(Gst.State.PLAYING)
        message = pipeline.get_bus().timed_pop_filtered(
            60 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
        )
        assert message is not None, "CUDA pipeline timed out"
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            pytest.fail(f"{error.message}\n{debug}")
    finally:
        pipeline.set_state(Gst.State.NULL)
        maps.restore()


def test_cuda_allocator_observer_detects_host_reads():
    pipeline = Gst.parse_launch(
        "videotestsrc num-buffers=1 ! video/x-raw,format=RGBA,width=128,height=128 "
        "! cudaupload name=upload ! video/x-raw(memory:CUDAMemory) ! fakesink"
    )
    maps = CudaAllocatorMaps()
    data = []

    def read_one_byte(_pad, info):
        buffer = info.get_buffer()
        maps.watch(buffer)
        data.append(buffer.extract_dup(0, 1))
        return Gst.PadProbeReturn.OK

    pipeline.get_by_name("upload").get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, read_one_byte
    )
    run_to_eos(pipeline, maps)

    assert len(data) == 1
    assert len(data[0]) == 1
    assert maps.host_maps == 1


def test_decode_detect_anonymize_encode_keeps_cuda_pixels_off_the_host(monkeypatch):
    monkeypatch.chdir(ROOT)
    assert (ROOT / "yolo11n.pt").is_file(), (
        "the CUDA regression needs local yolo11n.pt weights"
    )
    for name, element in (("mp_yolo", YOLOTransform), ("mp_anonymize", Anonymize)):
        if Gst.ElementFactory.find(name) is None:
            assert Gst.Element.register(None, name, Gst.Rank.NONE, element)

    pipeline = Gst.parse_launch(
        "filesrc location=data/people.mp4 ! qtdemux ! h264parse ! nvh264dec name=decoder "
        "! video/x-raw(memory:CUDAMemory),format=NV12 ! cudaconvert name=to_rgba "
        "! video/x-raw(memory:CUDAMemory),format=RGBA "
        "! mp_yolo name=detector model-name=yolo11n engine-name=pytorch device=cuda "
        "! mp_anonymize name=anonymizer mode=blur labels=person box-expansion=0.1 edge-fade=8 "
        "! cudaconvert name=to_nv12 ! video/x-raw(memory:CUDAMemory),format=NV12 "
        "! nvh264enc name=encoder bitrate=4000 gop-size=50 bframes=0 "
        "! video/x-h264,stream-format=byte-stream,alignment=au "
        "! fakesink name=sink sync=false"
    )
    maps = CudaAllocatorMaps()
    pad_checks = {}
    failures = []
    encoded_frames = 0

    def check_raw_frame(pad, info, name, pixel_format):
        buffer = info.get_buffer()
        caps = pad.get_current_caps()
        if not (
            caps.get_features(0).contains("memory:CUDAMemory")
            and caps.get_structure(0).get_string("format") == pixel_format
            and is_cuda_buffer(buffer)
        ):
            failures.append(
                f"{name} expected CUDA {pixel_format}, got {caps.to_string()}"
            )
            return Gst.PadProbeReturn.OK
        maps.watch(buffer)
        pad_checks[name] += 1
        return Gst.PadProbeReturn.OK

    def count_encoded_frame(_pad, _info):
        nonlocal encoded_frames
        encoded_frames += 1
        return Gst.PadProbeReturn.OK

    for element, pads in RAW_PADS.items():
        for direction, pixel_format in pads.items():
            name = f"{element}.{direction}"
            pad_checks[name] = 0
            pipeline.get_by_name(element).get_static_pad(direction).add_probe(
                Gst.PadProbeType.BUFFER, check_raw_frame, name, pixel_format
            )
    pipeline.get_by_name("sink").get_static_pad("sink").add_probe(
        Gst.PadProbeType.BUFFER, count_encoded_frame
    )
    run_to_eos(pipeline, maps)

    assert not failures, failures
    assert encoded_frames == FRAME_COUNT
    assert all(count == FRAME_COUNT for count in pad_checks.values()), pad_checks
    assert maps.device_maps > 0, "the observation did not see any CUDA frame maps"
    assert maps.host_maps == 0, (
        f"observed {maps.host_maps} host maps of CUDA frame memory"
    )
