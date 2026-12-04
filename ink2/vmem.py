"""Device byte buffers whose committed part is a prefix that grows and shrinks (ink2/grow.py with INK2_GROW_VMEM=1).

A buffer is a reservation of address space for its largest size; device memory is mapped under a prefix of it in
steps (one driver allocation per step), and taken back step by step from the end. The address of every byte is fixed
from the start, so tensors, tensor maps and CUDA graphs over the whole reservation stay valid while memory comes and
goes; what is not committed must not be touched (a kernel that reads it faults). The driver calls are the ones vLLM's
extensible KV cache uses (vllm/utils/vmm_driver.py); they do not wait for the GPU (measured 12-03 on driver 615:
73 us to commit and 98 us to release 64 MiB beside a busy GPU), so the caller orders them against the kernels itself:
release only behind an event of the stream whose kernels could still read the range.
"""
import torch


class TailBuffer:
    """a device buffer of up to max_bytes with a committed prefix"""

    def __init__(self, max_bytes, device):
        from vllm.utils.extensible_tensor import granule_size
        from vllm.utils.vmm_driver import get_vmm_driver
        dev = torch.device(device)
        self.index = dev.index if dev.index is not None else torch.cuda.current_device()
        self.drv = get_vmm_driver()
        self.drv.ensure_context(self.index)
        self.granule = granule_size(self.index)
        self.max_bytes = int(max_bytes)
        self.reserved = -(-max(self.max_bytes, 1) // self.granule) * self.granule
        self.base = self.drv.reserve(self.reserved)
        self.steps = []                 # (handle, offset, size) in commit order
        self.committed = 0              # bytes backed by device memory: [0, committed)
        self._view = None

    def view(self):
        """uint8 over the whole reservation (only [0, committed) may be read or written)"""
        if self._view is None:
            from vllm.utils.extensible_tensor import uint8_tensor_from_ptr
            self._view = uint8_tensor_from_ptr(self.base, self.max_bytes, self.index)
        return self._view

    def need(self, nbytes):
        """bytes a commit up to nbytes would map"""
        end = min(-(-int(nbytes) // self.granule) * self.granule, self.reserved)
        return max(0, end - self.committed)

    def commit_to(self, nbytes):
        """back [0, nbytes) (rounded up to the granule): one more step; returns the bytes mapped"""
        size = self.need(nbytes)
        if size == 0:
            return 0
        drv, addr = self.drv, self.base + self.committed
        drv.ensure_context(self.index)
        handle = drv.create(size, self.index, 0)
        try:
            drv.map(addr, size, handle)
            drv.set_access(addr, size, self.index)
        except Exception:
            drv.release(handle)
            raise
        self.steps.append((handle, self.committed, size))
        self.committed += size
        return size

    def release_to(self, nbytes):
        """give back the steps that lie wholly behind nbytes (a step is released as a whole or kept); returns the bytes
        unmapped. The caller has made sure nothing reads them any more."""
        keep = min(-(-int(nbytes) // self.granule) * self.granule, self.reserved)
        freed = 0
        self.drv.ensure_context(self.index)
        while self.steps and self.steps[-1][1] >= keep:
            handle, offset, size = self.steps.pop()
            self.drv.unmap(self.base + offset, size)
            self.drv.release(handle)
            self.committed = offset
            freed += size
        return freed

    def free(self):
        self.release_to(0)
        if self.base:
            self.drv.free_reserved(self.base, self.reserved)
            self.base = 0
