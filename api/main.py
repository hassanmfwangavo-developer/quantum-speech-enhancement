"""Local integration service. Audio stays in bounded, expiring memory storage."""
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import replace
from time import monotonic
from uuid import uuid4
from typing import Literal
import os
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response,JSONResponse
from starlette.concurrency import run_in_threadpool
from audio_pipeline import AudioPipeline,PipelineConfig,AudioError,ModelUnavailable
from audio_pipeline.ingestion import read_wav,wav_bytes
from audio_pipeline.denoisers import model_inventory
from evaluation.audio_metrics import comparison_data
from evaluation.benchmark import benchmark


class BodyLimit:
    def __init__(self,app,limit): self.app,self.limit=app,limit
    async def __call__(self,scope,receive,send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        headers=dict(scope['headers'])
        try:
            if int(headers.get(b'content-length',b'0'))>self.limit:
                return await JSONResponse({'detail':'Request exceeds byte limit'},413)(scope,receive,send)
        except ValueError:
            return await JSONResponse({'detail':'Invalid Content-Length'},400)(scope,receive,send)
        # Check the bounded body before invoking multipart parsing. Rejecting
        # midway through a parser could strand its temporary upload spool.
        body=bytearray()
        while True:
            msg=await receive()
            if msg['type']=='http.disconnect': return
            chunk=msg.get('body',b'')
            if len(body)+len(chunk)>self.limit:
                return await JSONResponse({'detail':'Request exceeds byte limit'},413)(scope,receive,send)
            body.extend(chunk)
            if not msg.get('more_body',False): break
        delivered=False
        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered=True
                return {'type':'http.request','body':bytes(body),'more_body':False}
            return await receive()
        await self.app(scope,bounded_receive,send)


class ResultStore:
    def __init__(self,max_items=8,ttl=600,max_bytes=12_000_000):
        self.items=OrderedDict(); self.max_items=max_items; self.ttl=ttl; self.max_bytes=max_bytes
    def cleanup(self):
        now=monotonic()
        for key in list(self.items):
            if now-self.items[key]['created']>=self.ttl: del self.items[key]
    def put(self,audio,metrics):
        self.cleanup()
        if len(audio)>self.max_bytes: raise AudioError("Result exceeds storage byte limit")
        while self.items and (len(self.items)>=self.max_items or sum(len(v['audio']) for v in self.items.values())+len(audio)>self.max_bytes):
            self.items.popitem(last=False)
        key=str(uuid4()); self.items[key]={'audio':audio,'metrics':metrics,'created':monotonic()}; return key
    def get(self,key):
        self.cleanup()
        if key not in self.items: raise HTTPException(404,'Result expired or unknown')
        return self.items[key]


def create_app(max_upload=8_000_000,store=None):
    store=store or ResultStore(); gate=asyncio.Semaphore(1)
    @asynccontextmanager
    async def lifespan(app):
        yield
        store.items.clear()
    app=FastAPI(title='Quantum Telephone Speech Enhancement',version='0.1.0',lifespan=lifespan)
    app.state.store=store
    origins=os.getenv('QUANTUM_CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(',')
    if '*' in origins: raise ValueError('Explicit CORS origins required')
    app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST'],allow_headers=['Content-Type'],allow_credentials=False)
    app.add_middleware(BodyLimit,limit=max_upload+65536)

    @app.exception_handler(AudioError)
    async def invalid(request,exc): return JSONResponse({'detail':str(exc)},422)
    @app.exception_handler(ModelUnavailable)
    async def unavailable(request,exc): return JSONResponse({'detail':str(exc)},503)

    async def load(file):
        try:
            payload=await file.read(max_upload+1)
            if len(payload)>max_upload: raise HTTPException(413,'Audio exceeds upload limit')
            return read_wav(payload,PipelineConfig(max_bytes=max_upload))
        finally: await file.close()

    @app.get('/api/health')
    async def health(): return {'status':'ok','version':'0.1.0','inference':'local CPU','storage':'memory, max 8 results, TTL 600 seconds by default'}

    @app.get('/api/models')
    async def models(): return {'models':await run_in_threadpool(model_inventory),'default':'rnnoise','selection_status':'provisional; speech/WER validation pending'}

    @app.post('/api/audio/inspect')
    async def inspect(file:UploadFile=File(...)):
        audio=await load(file)
        return {'metadata':audio.metadata,'warnings':audio.warnings,'comparison':comparison_data(audio.samples)}

    @app.post('/api/audio/enhance')
    async def enhance(file:UploadFile=File(...),model:Literal['auto','rnnoise','deepfilter','passthrough','dsp']='auto',wet:float=.8):
        audio=await load(file); config=PipelineConfig(model=model,wet=wet,fail_safe=True)
        async with gate:
            result=await run_in_threadpool(AudioPipeline(config).process_array,audio.samples)
            metrics={**result.metadata,'original':comparison_data(audio.samples),'enhanced':comparison_data(result.audio)}
            key=store.put(wav_bytes(result.audio),metrics)
        return {'id':key,'audio_url':f'/api/audio/result/{key}','metrics_url':f'/api/audio/metrics/{key}','metadata':result.metadata}

    @app.post('/api/audio/benchmark')
    async def measure(file:UploadFile=File(...),model:Literal['rnnoise','passthrough','dsp']='rnnoise'):
        audio=await load(file)
        if len(audio.samples)>40000: raise HTTPException(422,'Benchmark limited to five seconds')
        async with gate: return await run_in_threadpool(benchmark,audio.samples,model,1)

    @app.get('/api/audio/result/{key}')
    async def result(key:str):
        item=store.get(key)
        return Response(item['audio'],media_type='audio/wav',headers={'Content-Disposition':'attachment; filename="enhanced.wav"','Cache-Control':'no-store'})

    @app.get('/api/audio/metrics/{key}')
    async def metrics(key:str): return store.get(key)['metrics']
    return app


app=create_app()
