import time
import numpy as np
from fastapi.testclient import TestClient
from api.main import create_app,ResultStore
from audio_pipeline.ingestion import wav_bytes,read_wav


def test_api_upload_download_and_contract():
    app=create_app();payload=wav_bytes(np.zeros(800,np.float32))
    with TestClient(app) as client:
        assert client.get('/api/health').status_code==200
        assert client.get('/api/models').status_code==200
        assert client.get('/openapi.json').status_code==200
        assert client.post('/api/audio/inspect',files={'file':('x.wav',payload)}).status_code==200
        response=client.post('/api/audio/enhance?model=passthrough',files={'file':('../../escape.wav',payload)})
        assert response.status_code==200,response.text
        result=response.json();r=client.get(result['audio_url'])
        assert r.headers['content-type']=='audio/wav'
        assert read_wav(r.content).metadata['sample_count']==800
        assert client.get(result['metrics_url']).json()['enhanced']['stats']['samples']==800
        assert client.get('/api/audio/result/invalid').status_code==404
        assert client.post('/api/audio/enhance?wet=2',files={'file':('x.wav',payload)}).status_code==422
        assert client.post('/api/audio/enhance',files={'file':('x.wav',b'bad')}).status_code==422
        assert client.post('/api/audio/enhance?model=invalid',files={'file':('x.wav',payload)}).status_code==422
        assert client.options('/api/health',headers={'Origin':'https://untrusted.example','Access-Control-Request-Method':'GET'}).status_code==400
    assert not app.state.store.items


def test_limits_and_storage_eviction():
    store=ResultStore(max_items=1,ttl=.01,max_bytes=100)
    a=store.put(b'123',{});b=store.put(b'456',{})
    assert a not in store.items and b in store.items
    time.sleep(.02);store.cleanup();assert not store.items
    with TestClient(create_app(max_upload=128)) as client:
        assert client.post('/api/audio/inspect',files={'file':('x.wav',bytes(200))}).status_code==413
        assert client.post('/api/audio/inspect',content=bytes(70000),headers={'Content-Type':'application/octet-stream'}).status_code==413
        # No Content-Length: enforce the cap while receiving multipart chunks.
        def oversized():
            yield b'--testboundary\r\nContent-Disposition: form-data; name="file"; filename="x.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            for _ in range(18): yield bytes(4096)
            yield b'\r\n--testboundary--\r\n'
        assert client.post('/api/audio/inspect',content=oversized(),headers={'Content-Type':'multipart/form-data; boundary=testboundary'}).status_code==413
