# CUDA and Vulkan image ownership
# Copyright (C) 2024-2026 Collabora Ltd.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import ctypes
import os

from backend.cuda_driver import call_cuda_driver
from backend.gst.gst_vulkan import (
    check_vulkan,
    command_buffer_handle,
    declare,
    device_handle,
    gobject_address,
    queue_layout,
    vulkan_library,
    vulkan_loader,
)

SEMAPHORE_EXTENSIONS = ("VK_KHR_external_semaphore", "VK_KHR_external_semaphore_fd")
IMAGE_LAYOUT_UNDEFINED = 0
IMAGE_LAYOUT_GENERAL = 1
STAGE_TOP_OF_PIPE = 0x1
STAGE_BOTTOM_OF_PIPE = 0x2000
STAGE_ALL_COMMANDS = 0x10000
ACCESS_MEMORY_READ_WRITE = 0x8000 | 0x10000
QUEUE_FAMILY_EXTERNAL = 0xFFFFFFFE
OPAQUE_FD = 1
TIMELINE_SEMAPHORE = 1
CUDA_TIMELINE_SEMAPHORE_FD = 9
WAIT_FOREVER = (1 << 64) - 1

STYPE_SUBMIT_INFO = 4
STYPE_SEMAPHORE_CREATE_INFO = 9
STYPE_COMMAND_BUFFER_BEGIN_INFO = 42
STYPE_IMAGE_MEMORY_BARRIER = 45
STYPE_EXPORT_SEMAPHORE_CREATE_INFO = 1000077000
STYPE_SEMAPHORE_GET_FD_INFO = 1000079001
STYPE_SEMAPHORE_TYPE_CREATE_INFO = 1000207002
STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO = 1000207003
STYPE_SEMAPHORE_WAIT_INFO = 1000207004


class VkInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p)]


class VkSemaphoreCreateInfo(VkInfo):
    _fields_ = [("flags", ctypes.c_uint32)]


class VkExportSemaphoreCreateInfo(VkInfo):
    _fields_ = [("handleTypes", ctypes.c_uint32)]


class VkSemaphoreTypeCreateInfo(VkInfo):
    _fields_ = [("semaphoreType", ctypes.c_int), ("initialValue", ctypes.c_uint64)]


class VkSemaphoreGetFdInfo(VkInfo):
    _fields_ = [("semaphore", ctypes.c_uint64), ("handleType", ctypes.c_int)]


class VkTimelineSemaphoreSubmitInfo(VkInfo):
    _fields_ = [
        ("waitSemaphoreValueCount", ctypes.c_uint32),
        ("pWaitSemaphoreValues", ctypes.POINTER(ctypes.c_uint64)),
        ("signalSemaphoreValueCount", ctypes.c_uint32),
        ("pSignalSemaphoreValues", ctypes.POINTER(ctypes.c_uint64)),
    ]


class VkSubmitInfo(VkInfo):
    _fields_ = [
        ("waitSemaphoreCount", ctypes.c_uint32),
        ("pWaitSemaphores", ctypes.POINTER(ctypes.c_uint64)),
        ("pWaitDstStageMask", ctypes.POINTER(ctypes.c_uint32)),
        ("commandBufferCount", ctypes.c_uint32),
        ("pCommandBuffers", ctypes.POINTER(ctypes.c_void_p)),
        ("signalSemaphoreCount", ctypes.c_uint32),
        ("pSignalSemaphores", ctypes.POINTER(ctypes.c_uint64)),
    ]


class VkSemaphoreWaitInfo(VkInfo):
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("semaphoreCount", ctypes.c_uint32),
        ("pSemaphores", ctypes.POINTER(ctypes.c_uint64)),
        ("pValues", ctypes.POINTER(ctypes.c_uint64)),
    ]


class VkCommandBufferBeginInfo(VkInfo):
    _fields_ = [("flags", ctypes.c_uint32), ("pInheritanceInfo", ctypes.c_void_p)]


class VkImageSubresourceRange(ctypes.Structure):
    _fields_ = [
        ("aspectMask", ctypes.c_uint32),
        ("baseMipLevel", ctypes.c_uint32),
        ("levelCount", ctypes.c_uint32),
        ("baseArrayLayer", ctypes.c_uint32),
        ("layerCount", ctypes.c_uint32),
    ]


class VkImageMemoryBarrier(VkInfo):
    _fields_ = [
        ("srcAccessMask", ctypes.c_uint32),
        ("dstAccessMask", ctypes.c_uint32),
        ("oldLayout", ctypes.c_int),
        ("newLayout", ctypes.c_int),
        ("srcQueueFamilyIndex", ctypes.c_uint32),
        ("dstQueueFamilyIndex", ctypes.c_uint32),
        ("image", ctypes.c_uint64),
        ("subresourceRange", VkImageSubresourceRange),
    ]


class CudaExternalHandle(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("win32", ctypes.c_void_p * 2)]


class CudaExternalSemaphoreHandleDescription(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", CudaExternalHandle),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class CudaTimelineSemaphoreParams(ctypes.Structure):
    # CUDA's signal and wait structs place fence.value and flags at the same offsets.
    _fields_ = [
        ("value", ctypes.c_ulonglong),
        ("unused_params", ctypes.c_ulonglong * 8),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


declare(
    vulkan_loader,
    {
        "vkCreateSemaphore": (
            ctypes.c_int,
            [
                ctypes.c_void_p,
                ctypes.POINTER(VkSemaphoreCreateInfo),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ],
        ),
        "vkDestroySemaphore": (
            None,
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ),
        "vkBeginCommandBuffer": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.POINTER(VkCommandBufferBeginInfo)],
        ),
        "vkEndCommandBuffer": (ctypes.c_int, [ctypes.c_void_p]),
        "vkCmdPipelineBarrier": (
            None,
            [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(VkImageMemoryBarrier),
            ],
        ),
        "vkQueueSubmit": (
            ctypes.c_int,
            [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(VkSubmitInfo),
                ctypes.c_uint64,
            ],
        ),
        "vkWaitSemaphores": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.POINTER(VkSemaphoreWaitInfo), ctypes.c_uint64],
        ),
    },
)
GetSemaphoreFd = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(VkSemaphoreGetFdInfo),
    ctypes.POINTER(ctypes.c_int),
)


class ImageHandoff:
    def __init__(self, queue, image):
        self.queue = queue
        queue_info = queue_layout(queue)
        self.queue_handle = queue_info.queue
        self.queue_family = queue_info.family
        self.device = device_handle(queue.device)
        self.semaphore = ctypes.c_uint64()
        self.cuda_semaphore = ctypes.c_void_p()
        self.value = 0
        try:
            self.import_semaphore(queue.device)
            self.pool = queue.create_command_pool()
            self.release = self.record_barrier(image, release=True)
            self.acquire = self.record_barrier(image, release=False)
        except BaseException:
            self.close()
            raise

    def import_semaphore(self, device):
        export = VkExportSemaphoreCreateInfo(
            sType=STYPE_EXPORT_SEMAPHORE_CREATE_INFO, handleTypes=OPAQUE_FD
        )
        timeline = VkSemaphoreTypeCreateInfo(
            sType=STYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext=ctypes.addressof(export),
            semaphoreType=TIMELINE_SEMAPHORE,
        )
        info = VkSemaphoreCreateInfo(
            sType=STYPE_SEMAPHORE_CREATE_INFO, pNext=ctypes.addressof(timeline)
        )
        check_vulkan(
            "vkCreateSemaphore",
            vulkan_loader.vkCreateSemaphore(
                self.device, ctypes.byref(info), None, ctypes.byref(self.semaphore)
            ),
        )
        address = vulkan_library.gst_vulkan_device_get_proc_address(
            gobject_address(device), b"vkGetSemaphoreFdKHR"
        )
        if not address:
            raise RuntimeError("the Vulkan device cannot export semaphores")
        fd_info = VkSemaphoreGetFdInfo(
            sType=STYPE_SEMAPHORE_GET_FD_INFO,
            semaphore=self.semaphore.value,
            handleType=OPAQUE_FD,
        )
        fd = ctypes.c_int(-1)
        check_vulkan(
            "vkGetSemaphoreFdKHR",
            GetSemaphoreFd(address)(
                self.device, ctypes.byref(fd_info), ctypes.byref(fd)
            ),
        )
        description = CudaExternalSemaphoreHandleDescription(
            type=CUDA_TIMELINE_SEMAPHORE_FD
        )
        description.handle.fd = fd.value
        try:
            call_cuda_driver(
                "cuImportExternalSemaphore",
                ctypes.byref(self.cuda_semaphore),
                ctypes.addressof(description),
            )
        except BaseException:
            os.close(fd.value)
            raise

    def record_barrier(self, image, *, release):
        command = self.pool.create()
        handle = command_buffer_handle(command)
        begin = VkCommandBufferBeginInfo(sType=STYPE_COMMAND_BUFFER_BEGIN_INFO)
        barrier = VkImageMemoryBarrier(
            sType=STYPE_IMAGE_MEMORY_BARRIER,
            # CUDA replaces every pixel, so the previous Vulkan layout can be discarded.
            oldLayout=IMAGE_LAYOUT_UNDEFINED if release else IMAGE_LAYOUT_GENERAL,
            newLayout=IMAGE_LAYOUT_GENERAL,
            srcQueueFamilyIndex=self.queue_family if release else QUEUE_FAMILY_EXTERNAL,
            dstQueueFamilyIndex=QUEUE_FAMILY_EXTERNAL if release else self.queue_family,
            srcAccessMask=0,
            dstAccessMask=0 if release else ACCESS_MEMORY_READ_WRITE,
            image=image,
            subresourceRange=VkImageSubresourceRange(1, 0, 1, 0, 1),
        )
        src_stage = STAGE_ALL_COMMANDS if release else STAGE_TOP_OF_PIPE
        dst_stage = STAGE_BOTTOM_OF_PIPE if release else STAGE_ALL_COMMANDS
        check_vulkan(
            "vkBeginCommandBuffer",
            vulkan_loader.vkBeginCommandBuffer(handle, ctypes.byref(begin)),
        )
        vulkan_loader.vkCmdPipelineBarrier(
            handle, src_stage, dst_stage, 0, 0, None, 0, None, 1, ctypes.byref(barrier)
        )
        check_vulkan("vkEndCommandBuffer", vulkan_loader.vkEndCommandBuffer(handle))
        return command

    def submit(self, command, signal, wait=None):
        signal_value = ctypes.c_uint64(signal)
        command_handle = ctypes.c_void_p(command_buffer_handle(command))
        timeline = VkTimelineSemaphoreSubmitInfo(
            sType=STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            signalSemaphoreValueCount=1,
            pSignalSemaphoreValues=ctypes.pointer(signal_value),
        )
        submit = VkSubmitInfo(
            sType=STYPE_SUBMIT_INFO,
            pNext=ctypes.addressof(timeline),
            commandBufferCount=1,
            pCommandBuffers=ctypes.pointer(command_handle),
            signalSemaphoreCount=1,
            pSignalSemaphores=ctypes.pointer(self.semaphore),
        )
        if wait is not None:
            wait_value = ctypes.c_uint64(wait)
            wait_stage = ctypes.c_uint32(STAGE_ALL_COMMANDS)
            timeline.waitSemaphoreValueCount = 1
            timeline.pWaitSemaphoreValues = ctypes.pointer(wait_value)
            submit.waitSemaphoreCount = 1
            submit.pWaitSemaphores = ctypes.pointer(self.semaphore)
            submit.pWaitDstStageMask = ctypes.pointer(wait_stage)
        self.queue.submit_lock()
        try:
            check_vulkan(
                "vkQueueSubmit",
                vulkan_loader.vkQueueSubmit(
                    self.queue_handle, 1, ctypes.byref(submit), 0
                ),
            )
        finally:
            self.queue.submit_unlock()

    def transfer(self, copy, stream):
        release_value, copy_value, acquire_value = (
            self.value + 1,
            self.value + 2,
            self.value + 3,
        )
        self.submit(self.release, signal=release_value)
        wait_params = CudaTimelineSemaphoreParams(value=release_value)
        signal_params = CudaTimelineSemaphoreParams(value=copy_value)
        try:
            call_cuda_driver(
                "cuWaitExternalSemaphoresAsync",
                ctypes.byref(self.cuda_semaphore),
                ctypes.addressof(wait_params),
                1,
                stream,
            )
            call_cuda_driver("cuMemcpy2DAsync_v2", ctypes.addressof(copy), stream)
            call_cuda_driver(
                "cuSignalExternalSemaphoresAsync",
                ctypes.byref(self.cuda_semaphore),
                ctypes.addressof(signal_params),
                1,
                stream,
            )
            self.submit(self.acquire, wait=copy_value, signal=acquire_value)
        except BaseException:
            # Nothing is handed downstream on submission failure. Drain any work already queued.
            self.wait(release_value)
            call_cuda_driver("cuStreamSynchronize", stream)
            raise
        self.value = acquire_value
        return acquire_value

    def wait(self, value):
        target = ctypes.c_uint64(value)
        info = VkSemaphoreWaitInfo(
            sType=STYPE_SEMAPHORE_WAIT_INFO,
            semaphoreCount=1,
            pSemaphores=ctypes.pointer(self.semaphore),
            pValues=ctypes.pointer(target),
        )
        check_vulkan(
            "vkWaitSemaphores",
            vulkan_loader.vkWaitSemaphores(
                self.device, ctypes.byref(info), WAIT_FOREVER
            ),
        )

    def close(self):
        if self.cuda_semaphore:
            call_cuda_driver("cuDestroyExternalSemaphore", self.cuda_semaphore)
        if self.semaphore:
            vulkan_loader.vkDestroySemaphore(self.device, self.semaphore, None)
