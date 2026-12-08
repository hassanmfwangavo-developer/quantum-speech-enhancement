import asyncio
import threading
import time
import httpx
import numpy as np
from fastapi.testclient import TestClient
from starlette.responses import Response
from api.main import create_app,ResultStore
from api.resources import BodyLimit
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import wav_bytes


PAYLOAD=wav_bytes(np.zeros(800,np.float32))


def test_health_separates_service_from_model_readiness():
    inventory=lambda:[{'name':'rnnoise','neural':True,'available':False,'ready':False,'reason':'fixture unavailable'}]
    with TestClient(create_app(model_provider=inventory)) as client:
        result=client.get('/api/health').json()
        assert result['status']=='ok' and result['service_status']=='available'
        assert result['neural_ready'] is False and result['default_model_ready'] is False
        assert result['contract_version']=='1.1'
        assert not client.get('/api/models').json()['models'][0]['available']


def test_combined_result_storage_counts_serialized_metadata():
    store=ResultStore(max_bytes=100,max_items=8)
    first=store.put(b'123',{'value':'x'*50})
    second=store.put(b'456',{'value':'y'*50})
    assert first not in store.items and second in store.items
    assert sum(v['size'] for v in store.items.values())<=100


def test_concurrent_inference_is_rejected_without_queueing():
    started=threading.Event();release=threading.Event();active=[0,0]
    def processor(cfg,x,control):
        active[0]+=1;active[1]=max(active)
        try:
            started.set()
            while not release.wait(.005):control.check()
            return AudioPipeline(PipelineConfig(model='passthrough')).process_array(x)
        finally:active[0]-=1
    async def run():
        app=create_app(processor=processor)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            first=asyncio.create_task(client.post('/api/audio/enhance',files={'file':('x.wav',PAYLOAD)}))
            assert await asyncio.to_thread(started.wait,1)
            try:
                second=await client.post('/api/audio/enhance',files={'file':('x.wav',PAYLOAD)})
                assert second.status_code==429
            finally:release.set()
            assert (await first).status_code==200
            assert active[1]==1
        await app.state.jobs.shutdown()
    asyncio.run(run())


def test_timeout_retains_slot_until_worker_stops_and_drops_result():
    release=threading.Event()
    def processor(cfg,x,control):
        release.wait(1)  # emulate an uninterruptible native call, without CPU load
        return AudioPipeline(PipelineConfig(model='passthrough')).process_array(x)
    async def run():
        app=create_app(processor=processor,processing_timeout=.02,deadline_per_audio_second=0)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                first=await client.post('/api/audio/enhance',files={'file':('x.wav',PAYLOAD)})
                assert first.status_code==504 and app.state.jobs.busy
                second=await client.post('/api/audio/enhance',files={'file':('x.wav',PAYLOAD)})
                assert second.status_code==429
                release.set()
                for _ in range(100):
                    if not app.state.jobs.busy:break
                    await asyncio.sleep(.005)
                assert not app.state.jobs.busy and not app.state.store.items
        finally:release.set();await app.state.jobs.shutdown()
    asyncio.run(run())


def test_cancelled_request_signals_worker_and_never_stores_audio():
    started=threading.Event();stopped=threading.Event()
    def processor(cfg,x,control):
        started.set()
        try:
            while True:
                control.check();time.sleep(.005)
        finally:stopped.set()
    async def run():
        app=create_app(processor=processor)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            request=asyncio.create_task(client.post('/api/audio/enhance',files={'file':('x.wav',PAYLOAD)}))
            assert await asyncio.to_thread(started.wait,1)
            request.cancel()
            try:await request
            except asyncio.CancelledError:pass
            assert await asyncio.to_thread(stopped.wait,1)
            await asyncio.sleep(.01)
            assert not app.state.store.items and not app.state.jobs.busy
        await app.state.jobs.shutdown()
    asyncio.run(run())


def test_ingress_limits_are_applied_before_body_allocation():
    async def run():
        entered=asyncio.Event();release=asyncio.Event();statuses=[];received=[0]
        async def app(scope,receive,send):
            await receive();entered.set();await release.wait()
            await Response()(scope,receive,send)
        middleware=BodyLimit(app,limit=100,max_uploads=1)
        scope={'type':'http','method':'POST','path':'/api/audio/enhance','headers':[]}
        async def receive():received[0]+=1;return {'type':'http.request','body':b'a','more_body':False}
        async def send(msg):
            if msg['type']=='http.response.start':statuses.append(msg['status'])
        first=asyncio.create_task(middleware(scope,receive,send));await entered.wait()
        await middleware(scope,receive,send)
        assert statuses==[429] and received[0]==1
        release.set();await first
    asyncio.run(run())


def test_upload_timeout_and_disconnect_release_admission():
    async def run():
        statuses=[];called=[0]
        async def app(scope,receive,send):called[0]+=1
        middleware=BodyLimit(app,limit=100,read_timeout=.01,max_uploads=1)
        scope={'type':'http','method':'POST','headers':[]}
        async def stalled():await asyncio.sleep(1)
        async def disconnected():return {'type':'http.disconnect'}
        async def send(msg):
            if msg['type']=='http.response.start':statuses.append(msg['status'])
        await middleware(scope,stalled,send);await middleware(scope,disconnected,send)
        assert statuses==[408] and called[0]==0
        assert not middleware.uploads.locked() and not middleware.requests.locked()
    asyncio.run(run())


def test_inventory_rejects_unlaunchable_or_missing_assets(tmp_path,monkeypatch):
    from audio_pipeline.denoisers import model_inventory
    monkeypatch.setenv('QUANTUM_RNNOISE_LIBRARY',str(tmp_path/'missing.dll'))
    binary=tmp_path/'invalid.exe';binary.write_bytes(b'not a native executable')
    monkeypatch.setenv('QUANTUM_DEEPFILTER_BINARY',str(binary))
    entries={m['name']:m for m in model_inventory()}
    assert not entries['rnnoise']['ready'] and not entries['rnnoise']['available']
    assert not entries['deepfilter']['ready'] and not entries['deepfilter']['available']
