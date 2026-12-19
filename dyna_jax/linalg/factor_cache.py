"""Store of factorizations, addressed by integer handles.

JAX callbacks can only exchange arrays, so a factorization is kept here and JAX carries its handle (an int64
scalar). Later solves, including those of the backward pass, send the handle and the right-hand side only: the
matrix values never cross the boundary again, which matters because callback arguments are copied (about 0.1 s per
10 million values, measured). The factorizations of a backend of the host live in host memory; those of a backend
of the device (cuDSS) keep their factors on the GPU, and the store frees them when it evicts them.

The store keeps the most recent factorizations within a count and two memory budgets, one for the host
(``max_bytes``) and one for the GPU (``max_device_bytes``, 4 GiB by default: the card is shared). A solve that refers
to an evicted factorization raises `FactorizationEvictedError`; raise the budgets with `STORE.configure` when many
factorizations must stay alive together (large `vmap` batches).
"""
from __future__ import annotations

import itertools
import threading
from collections import OrderedDict


class FactorizationEvictedError(RuntimeError):
    """A solve refers to a factorization that is no longer stored."""


class FactorizationStore:
    def __init__(self, max_count: int = 64, max_bytes: int = 16 * 2**30, max_device_bytes: int = 4 * 2**30):
        self.max_count = max_count
        self.max_bytes = max_bytes
        self.max_device_bytes = max_device_bytes
        self._items: OrderedDict = OrderedDict()
        self._handles = itertools.count()
        self._lock = threading.Lock()
        self.created = 0                          # factorizations made since the start (for tests)

    def put(self, factorization, keep=()) -> int:
        """Store a factorization, evicting the oldest beyond the budgets but those of ``keep`` (handles: the earlier
        cases of one batch, which its later solves need; kept like the newest, beyond the budgets if they must be,
        until a later `put`); its handle."""
        with self._lock:
            handle = next(self._handles)
            self._items[handle] = factorization
            self.created += 1
            dropped = self._evict(keep)
        _release(dropped)
        return handle

    def get(self, handle: int):
        with self._lock:
            try:
                self._items.move_to_end(handle)
                return self._items[handle]
            except KeyError:
                raise FactorizationEvictedError(
                    f"factorization {handle} was evicted from the store (max_count={self.max_count}, "
                    f"max_bytes={self.max_bytes}, max_device_bytes={self.max_device_bytes}); raise them with "
                    "dyna_jax.linalg.STORE.configure()") from None

    def _evict(self, keep=()) -> list:
        """Drop the oldest factorizations beyond the budgets, always keeping the newest one and those of ``keep``
        (handles); beyond the budget of the device alone, only factorizations of the device (those of the host hold
        none of it). Return them (their memory on the device is freed by the caller, outside the lock)."""
        keep = {int(h) for h in keep}
        dropped = []
        for handle in list(self._items)[:-1]:                       # the oldest first, the newest kept
            host = len(self._items) > self.max_count or self.nbytes() > self.max_bytes
            if not host and self.device_nbytes() <= self.max_device_bytes:
                break
            if handle in keep:
                continue
            if host or getattr(self._items[handle], "device_nbytes", 0):
                dropped.append(self._items.pop(handle))
        return dropped

    def reserve_device(self, nbytes: int, keep=()) -> bool:
        """Evict the oldest factorizations on the device, but those of ``keep`` (handles), until ``nbytes`` more fit
        the budget of the device (called by a backend of the device before it factorizes: their memory is freed
        first); whether they fit."""
        keep = {int(h) for h in keep}
        with self._lock:
            dropped = []
            for handle in [h for h, f in self._items.items() if getattr(f, "device_nbytes", 0) and h not in keep]:
                if self.device_nbytes() + nbytes <= self.max_device_bytes:
                    break
                dropped.append(self._items.pop(handle))
            fits = self.device_nbytes() + nbytes <= self.max_device_bytes
        _release(dropped)
        return fits

    def _discard(self, handles) -> None:
        """Drop the factorizations of ``handles`` (those still stored) and free their memory."""
        with self._lock:
            dropped = [self._items.pop(int(h)) for h in handles if int(h) in self._items]
        _release(dropped)

    def nbytes(self) -> int:
        """The memory of the stored factors on the host."""
        return sum(f.nbytes for f in self._items.values())

    def device_nbytes(self) -> int:
        """The memory of the stored factors on the device (GPU)."""
        return sum(getattr(f, "device_nbytes", 0) for f in self._items.values())

    def clear(self) -> None:
        """Drop every factorization (and free the memory of those on the device)."""
        with self._lock:
            dropped = list(self._items.values())
            self._items.clear()
        _release(dropped)

    def configure(self, max_count: int | None = None, max_bytes: int | None = None,
                  max_device_bytes: int | None = None) -> None:
        """Set the factorization budget (a count, bytes on the host, bytes on the device) and evict older factors
        if necessary."""
        with self._lock:
            if max_count is not None:
                self.max_count = int(max_count)
            if max_bytes is not None:
                self.max_bytes = int(max_bytes)
            if max_device_bytes is not None:
                self.max_device_bytes = int(max_device_bytes)
            dropped = self._evict()
        _release(dropped)

    def __len__(self) -> int:
        return len(self._items)


def _release(factorizations) -> None:
    """Free the memory that factorizations of a backend of the device hold there (``release``, if they have one)."""
    for factorization in factorizations:
        release = getattr(factorization, "release", None)
        if release is not None:
            release()


#: The process-wide store of the factorizations (see the module): its budgets are set by `STORE.configure`.
STORE = FactorizationStore()
