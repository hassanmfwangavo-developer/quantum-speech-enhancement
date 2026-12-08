"""Local integration service. Audio stays in bounded, expiring memory storage."""
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import replace
from time import monotonic
from uuid import uuid4
from typing import Literal
import os
import json
from fastapi import FastAPI,UploadFile,File,HTTPException,Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response,JSONResponse
from starlette.concurrency import run_in_threadpool
from audio_pipeline import AudioPipeline,PipelineConfig,AudioError,ModelUnavailable
from audio_pipeline.ingestion import read_wav,wav_bytes
from audio_pipeline.denoisers import model_inventory
from evaluation.audio_metrics import comparison_data
from evaluation.benchmark import benchmark
from audio_pipeline.control import ProcessingTimeout,ProcessingCancelled
from .resources import BodyLimit,JobManager
from .asr import Transcriber,SAMPLE_RATE


class ResultStore:
    def __init__(self,max_items=8,ttl=600,max_bytes=12_000_000):
        self.items=OrderedDict(); self.max_items=max_items; self.ttl=ttl; self.max_bytes=max_bytes
    def cleanup(self):
        now=monotonic()
        for key in list(self.items):
            if now-self.items[key]['created']>=self.ttl: del self.items[key]
    def put(self,audio,metrics):
        self.cleanup()
        metadata=json.dumps(metrics,allow_nan=False,separators=(',',':')).encode('utf-8')
        size=len(audio)+len(metadata)
        if size>self.max_bytes: raise AudioError("Result exceeds combined audio/metadata storage limit")
        while self.items and (len(self.items)>=self.max_items or sum(v['size'] for v in self.items.values())+size>self.max_bytes):
            self.items.popitem(last=False)
        key=str(uuid4()); self.items[key]={'audio':audio,'metrics_json':metadata,'size':size,'created':monotonic()}; return key
    def get(self,key):
        self.cleanup()
        if key not in self.items: raise HTTPException(404,'Result expired or unknown')
        value=self.items[key]
        return {'audio':value['audio'],'metrics':json.loads(value['metrics_json'])}


def create_app(max_upload=8_000_000,store=None,*,processing_timeout=None,max_uploads=2,max_requests=8,model_provider=None,processor=None,transcriber=None,asr_timeout=None,max_seconds=None,deadline_per_audio_second=None):
    # Voice notes and real calls run past a minute, and DeepFilterNet streams at ~1-5x real time on a
    # laptop CPU (slower while the machine is busy), so each job's deadline grows with the clip:
    # max(processing_timeout, 1.5 s per audio second) for cleaning, which still fails a clip running
    # below ~0.7x real time. Whisper on CPU is slower, and re-decodes noisy passages up to 3 times:
    # max(ASR timeout, 8x that rate per audio second).
    # deadline_per_audio_second=0 keeps a fixed deadline.
    processing_timeout=float(os.getenv('QUANTUM_PROCESSING_TIMEOUT','20')) if processing_timeout is None else processing_timeout
    max_seconds=float(os.getenv('QUANTUM_MAX_SECONDS','180')) if max_seconds is None else max_seconds
    rate=float(os.getenv('QUANTUM_DEADLINE_PER_AUDIO_SECOND','1.5')) if deadline_per_audio_second is None else deadline_per_audio_second
    enhance_deadline=lambda seconds:max(processing_timeout,rate*seconds)
    asr_deadline=lambda seconds:max(asr_jobs.timeout,8*rate*seconds)
    store=store or ResultStore(); jobs=JobManager(processing_timeout)
    # Separate slot and a longer deadline: CPU Whisper is slower than enhancement.
    asr=transcriber or Transcriber()
    asr_jobs=JobManager(asr_timeout or float(os.getenv('QUANTUM_ASR_TIMEOUT','180')))
    provider=model_provider or model_inventory
    process=processor or (lambda cfg,x,control:AudioPipeline(cfg).process_array(x,control=control))
    inventory={'models':None,'checked':0.}
    inventory_lock=asyncio.Lock()
    async def readiness():
        if inventory['models'] is not None and (monotonic()-inventory['checked']<30 or jobs.busy):return inventory['models']
        async with inventory_lock:
            if jobs.busy:return inventory['models'] or []
            inventory['models']=await jobs.execute(lambda control:provider())
            inventory['checked']=monotonic()
            return inventory['models']
    @asynccontextmanager
    async def lifespan(app):
        await readiness()
        try:yield
        finally:
            await jobs.shutdown(); await asr_jobs.shutdown()
            from audio_pipeline.denoisers.supplier_worker import shutdown_worker
            await asyncio.to_thread(shutdown_worker)
            store.items.clear()
    app=FastAPI(title='Quantum Telephone Speech Enhancement',version='0.2.0',lifespan=lifespan)
    app.state.store=store; app.state.jobs=jobs
    app.state.contract_version='1.1'
    origins=os.getenv('QUANTUM_CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(',')
    if '*' in origins: raise ValueError('Explicit CORS origins required')
    app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST'],allow_headers=['Content-Type'],allow_credentials=False)
    app.add_middleware(BodyLimit,limit=max_upload+65536,max_uploads=max_uploads,max_requests=max_requests)

    @app.exception_handler(AudioError)
    async def invalid(request,exc): return JSONResponse({'detail':str(exc)},422)
    @app.exception_handler(ModelUnavailable)
    async def unavailable(request,exc): return JSONResponse({'detail':str(exc)},503)
    @app.exception_handler(ProcessingTimeout)
    async def timeout(request,exc):return JSONResponse({'detail':str(exc)},504)
    @app.exception_handler(ProcessingCancelled)
    async def cancelled(request,exc):return JSONResponse({'detail':str(exc)},499)

    async def load(file):
        try:
            payload=await file.read(max_upload+1)
            if len(payload)>max_upload: raise HTTPException(413,'Audio exceeds upload limit')
            return read_wav(payload,PipelineConfig(max_bytes=max_upload,max_seconds=max_seconds))
        finally: await file.close()

    @app.get('/api/health')
    async def health():
        available=await readiness()
        return {'status':'ok','max_seconds':max_seconds,'processing_timeout_seconds':processing_timeout,'deadline_per_audio_second':rate,'service_status':'available','version':'0.2.0','contract_version':'1.1',
                'neural_ready':any(m.get('neural') and m.get('ready') for m in available),
                'default_model_ready':any(m.get('name')=='rnnoise' and m.get('ready') for m in available),
                'readiness_age_seconds':monotonic()-inventory['checked'] if inventory['models'] is not None else None,
                'processing_busy':jobs.busy,'inference':'local CPU',
                'asr':await asyncio.to_thread(asr.status),
                'storage':'bounded audio plus serialized metadata, max 8 results, TTL 600 seconds by default'}

    @app.get('/api/models')
    async def models(): return {'models':await readiness(),'default':'rnnoise','contract_version':'1.1','selection_status':'Modern RNNoise baseline retained; explicit rnnoise_legacy low-delay development option. Speech/WER and exact weight rights review remain pending.'}

    @app.post('/api/audio/inspect')
    async def inspect(file:UploadFile=File(...)):
        audio=await load(file)
        return {'metadata':audio.metadata,'warnings':audio.warnings,'comparison':comparison_data(audio.samples)}

    @app.post('/api/audio/enhance')
    async def enhance(request:Request,file:UploadFile=File(...),model:Literal['auto','rnnoise','rnnoise_legacy','deepfilter','deepfilter_ft_v1_experimental','deepfilter_ft_v1_streaming','deepfilter_runb','passthrough','dsp']='auto',wet:float=.8):
        audio=await load(file); config=PipelineConfig(model=model,wet=wet,fail_safe=True,max_seconds=max_seconds)
        def job(control):
            result=process(config,audio.samples,control)
            metrics={**result.metadata,'original':comparison_data(audio.samples),'enhanced':comparison_data(result.audio)}
            payload=wav_bytes(result.audio);control.check()
            return result,metrics,payload
        result,metrics,payload=await jobs.execute(job,request,enhance_deadline(len(audio.samples)/SAMPLE_RATE))
        key=store.put(payload,metrics)
        return {'id':key,'audio_url':f'/api/audio/result/{key}','metrics_url':f'/api/audio/metrics/{key}','metadata':result.metadata,'contract_version':'1.1'}

    @app.post('/api/audio/benchmark')
    async def measure(request:Request,file:UploadFile=File(...),model:Literal['rnnoise','rnnoise_legacy','deepfilter_ft_v1_streaming','deepfilter_runb','passthrough','dsp']='rnnoise'):
        audio=await load(file)
        if len(audio.samples)>40000: raise HTTPException(422,'Benchmark limited to five seconds')
        return await jobs.execute(lambda control:benchmark(audio.samples,model,1,control=control),request)

    @app.get('/api/asr')
    async def asr_status(): return await asyncio.to_thread(asr.status)

    @app.post('/api/audio/transcribe')
    async def transcribe(request:Request,file:UploadFile|None=File(None),before:UploadFile|None=File(None),after:UploadFile|None=File(None),language:Literal['auto','sw','en']='auto'):
        """Local offline Whisper; same model and settings for every clip. Nothing is logged or stored.
        `file`: one clip -> {text, language, ...} (the dashboard sends original and cleaned in turn).
        `before` (+ optional `after`): both in one call -> {before, after, ...} (scripts/measure_live_wer.py)."""
        if file is not None and before is None and after is None:
            audio=await load(file)
            if len(audio.samples)>max_seconds*SAMPLE_RATE:
                raise HTTPException(422,f'transcription limited to {max_seconds:g} seconds')
            text=await asr_jobs.execute(lambda control:asr.transcribe(audio.samples,language,control),request,
                                        asr_deadline(len(audio.samples)/SAMPLE_RATE))
            return JSONResponse(text,headers={'Cache-Control':'no-store'})
        if before is None or file is not None:
            raise HTTPException(422,"send either 'file', or 'before' (and optionally 'after')")
        clips={'before':await load(before)}
        if after is not None: clips['after']=await load(after)
        for name,audio in clips.items():
            if len(audio.samples)>max_seconds*SAMPLE_RATE:
                raise HTTPException(422,f'{name}: transcription limited to {max_seconds:g} seconds')
        def job(control):
            return {name:asr.transcribe(audio.samples,language,control) for name,audio in clips.items()}
        texts=await asr_jobs.execute(job,request,asr_deadline(sum(len(a.samples) for a in clips.values())/SAMPLE_RATE))
        return JSONResponse({**texts,'asr_model':asr.model_name,'language_setting':language,
                             'engine':'faster-whisper, local CPU, int8','contract_version':'1.1'},
                            headers={'Cache-Control':'no-store'})

    @app.post('/api/audio/convert')
    async def convert(request:Request,file:UploadFile=File(...)):
        """Any audio/video file -> 8 kHz mono PCM16 WAV, for formats the browser can't decode
        (AMR, 3GP, GSM, µ-law/A-law WAV, WMA, ...). Local decoding only; nothing is stored."""
        try:
            payload=await file.read(max_upload+1)
        finally: await file.close()
        if len(payload)>max_upload: raise HTTPException(413,'Audio exceeds upload limit')
        from audio_pipeline.decode_any import decode_to_8k
        name=(file.filename or '')[:255]
        samples,decoder=await jobs.execute(lambda control:decode_to_8k(payload,filename=name),request)
        return Response(wav_bytes(samples),media_type='audio/wav',
                        headers={'Cache-Control':'no-store','X-Audio-Decoder':decoder,'Access-Control-Expose-Headers':'X-Audio-Decoder'})

    @app.get('/api/audio/result/{key}')
    async def result(key:str):
        item=store.get(key)
        return Response(item['audio'],media_type='audio/wav',headers={'Content-Disposition':'attachment; filename="enhanced.wav"','Cache-Control':'no-store'})

    @app.get('/api/audio/metrics/{key}')
    async def metrics(key:str): return store.get(key)['metrics']
    return app


app=create_app()
