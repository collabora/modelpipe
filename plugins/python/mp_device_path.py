# Copyright (C) 2026 Collabora Ltd.
# SPDX-License-Identifier: MPL-2.0

"""Report GStreamer's negotiated video links while its pipeline runs."""

import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402


DOWNLOADERS = {
    "cudadownload",
    "d3d11download",
    "d3d12download",
    "gldownload",
    "vulkandownload",
}
COMPLETE = Gst.MessageType.EOS | Gst.MessageType.ERROR | Gst.MessageType.APPLICATION
RAW_VIDEO = {"video/x-raw", "video/x-bayer"}


def iterate(make_iterator):
    iterator = make_iterator()
    while True:
        result, item = iterator.next()
        if result == Gst.IteratorResult.RESYNC:
            iterator.resync()
        elif result == Gst.IteratorResult.OK:
            yield item
        else:
            break


def video(caps):
    if caps is None or not caps.is_fixed():
        return None
    structure = caps.get_structure(0)
    media = structure.get_name()
    if not media.startswith("video/") and media != "image/jpeg":
        return None
    features = caps.get_features(0)
    memory = next(
        (
            features.get_nth(i).removeprefix("memory:")
            for i in range(features.get_size())
            if features.get_nth(i).startswith("memory:")
        ),
        "unknown" if features.is_any() else "SystemMemory",
    )
    return media, memory, structure.get_string("format") or media


def factory_name(element):
    factory = element.get_factory()
    return factory.get_name() if factory else ""


def capabilities(element, memory, pixel_format):
    declared = getattr(element, "FRAME_CAPABILITIES", None)
    if declared is None:
        return None, None
    from backend.video_frame import ANY_PIXEL_FORMAT, CUDA_MEMORY, SYSTEM_MEMORY

    memory_types = {"SystemMemory": SYSTEM_MEMORY, "CUDAMemory": CUDA_MEMORY}
    accepts_pixel_format = (
        ANY_PIXEL_FORMAT in declared.pixel_formats
        or pixel_format in declared.pixel_formats
    )
    if (
        memory_types.get(memory) not in declared.memory_types
        or not accepts_pixel_format
    ):
        raise ValueError(
            f"{element.get_name()} does not accept {memory} {pixel_format}"
        )
    contract = f"{','.join(declared.memory_types)}/{','.join(declared.pixel_formats)}"
    if memory == "CUDAMemory":
        if declared.reads_pixels:
            return (
                contract,
                f"CUDA producer event wait or memory sync ({declared.synchronization})",
            )
        return contract, "none declared"
    return contract, None


class DevicePath:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.watched = set()
        self.links = {}
        self.input_caps = {}
        self.explicit_downloaders = set()
        self.error = None
        pipeline.connect("deep-element-added", self.element_added)
        for element in iterate(pipeline.iterate_recurse):
            if factory_name(element) in DOWNLOADERS:
                self.explicit_downloaders.add(element)
            self.watch_element(element)

    def element_added(self, _pipeline, _bin, element):
        self.watch_element(element)

    def watch_element(self, element):
        element.connect("pad-added", lambda _, pad: self.watch_pad(pad))
        for pad in iterate(element.iterate_pads):
            self.watch_pad(pad)

    def watch_pad(self, pad):
        if pad not in self.watched:
            self.watched.add(pad)
            pad.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, self.event)

    def event(self, pad, info):
        event = info.get_event()
        if event.type != Gst.EventType.CAPS:
            return Gst.PadProbeReturn.OK
        caps = event.parse_caps()
        spec = video(caps)
        if pad.get_direction() == Gst.PadDirection.SINK:
            # A transform can emit its output CAPS before the input CAPS
            # become sticky. Capture the input ahead of its event handler.
            self.input_caps[pad] = spec
            return Gst.PadProbeReturn.OK
        peer = pad.get_peer()
        if spec is None or peer is None:
            return Gst.PadProbeReturn.OK
        link = (pad.get_path_string(), peer.get_path_string())
        try:
            detail = self.describe(pad, peer, spec)
        except ValueError as error:
            pad.add_probe(
                Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST,
                lambda *_: Gst.PadProbeReturn.DROP,
            )
            self.error = f"{' -> '.join(link)}: {error}"
            self.pipeline.post_message(
                Gst.Message.new_application(
                    self.pipeline, Gst.Structure.new_empty("mp-device-path-error")
                )
            )
            return Gst.PadProbeReturn.DROP
        description = (caps.to_string(), detail)
        if self.links.get(link) != description:
            self.links[link] = description
            print(
                f"device-path {' -> '.join(link)} | {detail} | {caps.to_string()}",
                file=sys.stderr,
                flush=True,
            )
        return Gst.PadProbeReturn.OK

    def describe(self, pad, peer, spec):
        source = pad.get_parent_element()
        target = peer.get_parent_element()
        media, memory, pixel_format = spec
        transfer = "none"
        sync = "none declared" if memory == "SystemMemory" else "backend-managed"
        contract = None
        if media in RAW_VIDEO and source is not None:
            inputs = {
                input_spec[1]
                for sink in iterate(source.iterate_sink_pads)
                if (input_spec := self.input_caps.get(sink))
                and input_spec[0] in RAW_VIDEO
            }
            if (
                memory == "SystemMemory"
                and inputs - {"SystemMemory", "unknown"}
                and not isinstance(source, Gst.Bin)
            ):
                if source not in self.explicit_downloaders:
                    raise ValueError(
                        f"implicit frame download at {source.get_name()}; add an explicit downloader"
                    )
                transfer = f"download {'/'.join(sorted(inputs))} -> {memory}"
            elif memory != "SystemMemory" and inputs == {"SystemMemory"}:
                transfer = f"upload SystemMemory -> {memory}"
            elif inputs and memory not in inputs:
                transfer = f"{'/'.join(sorted(inputs))} -> {memory}"
            if memory == "SystemMemory" and not inputs and self.hardware_decoder(pad):
                raise ValueError(
                    f"implicit frame download at {source.get_name()}; select device-memory caps and add an explicit downloader"
                )
            if target:
                contract, declared_sync = capabilities(target, memory, pixel_format)
                if declared_sync:
                    sync = declared_sync
                if factory_name(target) == "mp_cudatovulkan":
                    sync = "CUDA producer wait and CUDA/Vulkan timeline semaphore"
                if memory == "CUDAMemory" and factory_name(target) == "cudadownload":
                    sync = "CUDA copy completion"
        return " | ".join(
            filter(
                None,
                (
                    f"{memory} {pixel_format}",
                    f"transfer={transfer}",
                    f"sync={sync}",
                    f"consumer={contract}" if contract else None,
                ),
            )
        )

    @staticmethod
    def hardware_decoder(pad):
        factory = pad.get_parent_element().get_factory()
        if not factory or not {"Hardware", "Decoder"} <= set(
            factory.get_metadata("klass").split("/")
        ):
            return False
        caps = pad.get_pad_template_caps()
        # v4l2 decoders output DMABuf frames, which the CPU maps without a copy
        host_mapped = {"memory:SystemMemory", "memory:DMABuf"}
        return any(
            features.get_nth(i).startswith("memory:")
            and features.get_nth(i) not in host_mapped
            for index in range(caps.get_size())
            for features in [caps.get_features(index)]
            for i in range(features.get_size())
        )


def main(argv):
    eos_on_interrupt = False
    while argv and argv[0].startswith("-"):
        option, *argv = argv
        if option in {"-e", "--eos-on-shutdown"}:
            eos_on_interrupt = True
        elif option not in {"-q", "--quiet", "-v", "--verbose"}:
            print(
                f"mp-launch: unsupported GStreamer option in --device-path mode: {option}",
                file=sys.stderr,
            )
            return 2
    Gst.init(None)
    try:
        pipeline = Gst.parse_launchv(argv)
    except GLib.Error as error:
        print(f"mp-launch: {error.message}", file=sys.stderr)
        return 1
    if not isinstance(pipeline, Gst.Pipeline):
        container = Gst.Pipeline.new()
        container.add(pipeline)
        pipeline = container
    report = DevicePath(pipeline)
    bus = pipeline.get_bus()
    try:
        state = pipeline.set_state(Gst.State.PLAYING)
        while True:
            try:
                timeout = (
                    0 if state == Gst.StateChangeReturn.FAILURE else Gst.SECOND // 10
                )
                message = bus.timed_pop_filtered(timeout, COMPLETE)
            except KeyboardInterrupt:
                if eos_on_interrupt:
                    eos_on_interrupt = False
                    pipeline.send_event(Gst.Event.new_eos())
                    continue
                return 130
            if report.error:
                print(f"mp-launch: {report.error}", file=sys.stderr)
                return 1
            if message and message.type == Gst.MessageType.ERROR:
                error, debug = message.parse_error()
                print(
                    f"mp-launch: {message.src.get_path_string()}: {error.message}\n{debug}",
                    file=sys.stderr,
                )
                return 1
            if message and message.type == Gst.MessageType.EOS:
                return 0
            if state == Gst.StateChangeReturn.FAILURE:
                return 1
    finally:
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
