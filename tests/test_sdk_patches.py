"""The SDK's session lock must survive a call cancelled while it waits."""

import asyncio
import threading

from grpclib.client import Channel
from viam.sessions_client import SessionsClient

import vla.main  # noqa: F401 - applies the patch


def test_session_lock_is_released_when_a_waiting_call_is_cancelled():
    async def scenario():
        sc = SessionsClient(Channel("127.0.0.1", 1), "127.0.0.1:1", None)
        sc._lock.acquire()  # a heartbeat tick slow to return
        threading.Timer(0.3, sc._lock.release).start()

        async def call():  # every safety-monitored RPC does this first
            async with sc._acquire_lock_async():
                pass

        try:
            await asyncio.wait_for(call(), 0.1)  # the controller's per-RPC bound
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(0.6)
        return sc._lock.locked()

    assert asyncio.run(scenario()) is False
