"""Module entrypoint.

Importing the service classes is what registers them: EasyResource
registers each subclass at class-definition time. run_from_registry then
serves everything in the registry.
"""

import asyncio
from contextlib import asynccontextmanager

from viam import logging as viam_logging
from viam.module.module import Module
from viam.sessions_client import SessionsClient

from vla.controller.g2 import G2Controller  # noqa: F401 - import registers the model
from vla.controller.service import VLAController  # noqa: F401 - import registers the model
from vla.policy.service import VLAPolicy  # noqa: F401 - import registers the model

# The vla.* loggers are plain stdlib loggers with no handler, so only WARNING and
# above escaped (via Python's last-resort stderr handler, which viam-server logs
# as errors). Registering their parent with viam.logging forwards every vla.*
# record to viam-server at its own level, honoring the module's configured log
# level -- including INFO lines like the lazy install's progress and "policy ready".
viam_logging.getLogger("vla")


@asynccontextmanager
async def _acquire_lock_async(self):
    """Every safety-monitored RPC to the parent takes the session lock first, in a
    pool thread. viam-sdk (0.85-0.86) leaks it when the waiting call is cancelled --
    the thread still acquires, nobody releases -- so one arm move that times out
    while a heartbeat holds the lock wedges every later arm call. Release it once
    the abandoned acquire lands, from the pool thread: reset() blocks the loop
    thread on this lock, so a release queued on the loop could deadlock.
    Mirrors viamrobotics/viam-python-sdk#1328."""
    acquired = self._pool.submit(self._lock.acquire)
    try:
        await asyncio.wrap_future(acquired)
    except asyncio.CancelledError:
        # a cancel drops an acquire that has not started; a running one is released when it lands
        acquired.add_done_callback(lambda f: f.cancelled() or self._lock.release())
        raise
    try:
        yield
    finally:
        self._lock.release()


# ponytail: remove once viam-sdk releases the lock on cancel
SessionsClient._acquire_lock_async = _acquire_lock_async

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
