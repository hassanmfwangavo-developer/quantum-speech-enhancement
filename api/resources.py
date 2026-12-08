"""Fail-fast admission and cancellation that retains a slot until work stops."""
import asyncio
from time import monotonic
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from audio_pipeline.control import ProcessingControl


class BodyLimit:
    def __init__(self, app, limit, max_uploads=2, max_requests=8, read_timeout=15):
        self.app, self.limit, self.read_timeout = app, limit, read_timeout
        self.uploads = asyncio.Semaphore(max_uploads)
        self.requests = asyncio.Semaphore(max_requests)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http': return await self.app(scope, receive, send)
        if self.requests.locked():
            return await JSONResponse({'detail':'Concurrent request limit reached'},429)(scope,receive,send)
        await self.requests.acquire()
        upload_slot = False
        try:
            if scope['method'] != 'POST': return await self.app(scope,receive,send)
            if self.uploads.locked():
                return await JSONResponse({'detail':'Concurrent upload limit reached'},429)(scope,receive,send)
            await self.uploads.acquire(); upload_slot=True
            try:
                length=int(dict(scope['headers']).get(b'content-length',b'0'))
                if length<0:raise ValueError()
            except ValueError:
                return await JSONResponse({'detail':'Invalid Content-Length'},400)(scope,receive,send)
            if length>self.limit:
                return await JSONResponse({'detail':'Request exceeds byte limit'},413)(scope,receive,send)
            body=bytearray(); deadline=monotonic()+self.read_timeout
            while True:
                remaining=deadline-monotonic()
                if remaining<=0:
                    return await JSONResponse({'detail':'Upload deadline exceeded'},408)(scope,receive,send)
                try:msg=await asyncio.wait_for(receive(),timeout=remaining)
                except asyncio.TimeoutError:
                    return await JSONResponse({'detail':'Upload deadline exceeded'},408)(scope,receive,send)
                if msg['type']=='http.disconnect':return
                chunk=msg.get('body',b'')
                if len(body)+len(chunk)>self.limit:
                    return await JSONResponse({'detail':'Request exceeds byte limit'},413)(scope,receive,send)
                body.extend(chunk)
                if not msg.get('more_body',False):break
            delivered=False
            async def bounded_receive():
                nonlocal delivered
                if not delivered:
                    delivered=True
                    return {'type':'http.request','body':bytes(body),'more_body':False}
                return await receive()
            await self.app(scope,bounded_receive,send)
        finally:
            if upload_slot:self.uploads.release()
            self.requests.release()


class JobManager:
    def __init__(self, timeout=20):
        self.timeout=timeout
        self.slot=asyncio.Semaphore(1)
        self.jobs={}

    @property
    def busy(self):return self.slot.locked()

    async def execute(self, function, request=None, timeout=None):
        """timeout: per-job deadline in seconds (e.g. scaled to the clip length); default self.timeout."""
        if self.slot.locked():raise HTTPException(429,'Processing slot busy; retry later')
        await self.slot.acquire()
        control=ProcessingControl(self.timeout if timeout is None else timeout)
        task=asyncio.create_task(asyncio.to_thread(function,control))
        self.jobs[task]=control
        def completed(done):
            self.jobs.pop(done,None)
            self.slot.release()
            if not done.cancelled():done.exception()  # retrieve unobserved cancelled-request errors
        task.add_done_callback(completed)
        try:
            while True:
                done,_=await asyncio.wait({task},timeout=min(.05,max(.001,control.remaining)))
                if done:
                    control.check()
                    return task.result()
                if request is not None and await request.is_disconnected():
                    control.cancelled.set()
                    raise HTTPException(499,'Caller disconnected; processing cancellation requested')
                control.check()
        except BaseException:
            control.cancelled.set()
            # Do not cancel the to_thread task or release its slot early: a
            # timed-out native call can still be running until the next check.
            raise

    async def shutdown(self):
        for control in self.jobs.values():control.cancelled.set()
        if self.jobs:
            await asyncio.wait(list(self.jobs),timeout=2)
