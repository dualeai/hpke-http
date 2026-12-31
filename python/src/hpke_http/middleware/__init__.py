"""Optional adapters for requests, live SSE replies, and WebSockets. The HTTPX2 client has no WebSockets.

Import each adapter from the module of its library:

- ``hpke_http.middleware.httpx2.HPKEEndpoint`` and ``HPKEAsyncClient``
- ``hpke_http.middleware.aiohttp.HPKEEndpoint`` and ``HPKEClientSession``
- ``hpke_http.middleware.fastapi.HPKEMiddleware`` for FastAPI and Starlette

The adapters run on asyncio only. An ``HPKEEndpoint`` takes the trusted roots
of the service, or a pinned server key, and is shared by the clients of one
event loop.
"""

from hpke_http.middleware._shared_key import KeyLease

__all__ = ["KeyLease"]
