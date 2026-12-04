"""Diagnostic component scopes inside the actual one-frame CPU graph.

Instrumentation is excluded from throughput/latency comparisons. Restricted
local model loading only; no data/model download or official evaluation.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,importlib.util,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil,torch
from torch import nn
from audio_pipeline import PipelineConfig
from audio_pipeline.streaming import StreamingSession
from audio_pipeline.ingestion import read_wav,float_to_pcm

BASE='8a050c12a44ac591623ee0e395109407ef1fa6b4'


def engine_module(revision=None,*,isolated=False,source_file=None):
    if revision is None and not isolated and source_file is None:
        from audio_pipeline.denoisers import deepfilter_stream
        return deepfilter_stream
    data=(subprocess.check_output(['git','show',revision+':audio_pipeline/denoisers/deepfilter_stream.py'],cwd=ROOT)
        if revision else Path(source_file or ROOT/'audio_pipeline/denoisers/deepfilter_stream.py').read_bytes())
    scratch=ROOT/'work/streaming-cpu-pass';scratch.mkdir(parents=True,exist_ok=True)
    file=scratch/('baseline_'+hashlib.sha256(data).hexdigest()[:16]+'.py')
    if file.exists() and file.read_bytes()!=data:raise RuntimeError('Preserve existing baseline snapshot')
    file.write_bytes(data)
    name='audio_pipeline.denoisers._cpu_'+hashlib.sha256(data).hexdigest()[:16]
    spec=importlib.util.spec_from_file_location(name,file);module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module


class ScopedUnary(nn.Module):
    def __init__(self,layer,name):super().__init__();self.layer=layer;self.label=name
    def forward(self,x):
        token=torch.ops.profiler._record_function_enter_new(self.label)
        y=self.layer(x)
        torch.ops.profiler._record_function_exit._RecordFunction(token)
        return y


class ScopedGRU(nn.Module):
    def __init__(self,layer):super().__init__();self.layer=layer
    def forward(self,x,h):
        token=torch.ops.profiler._record_function_enter_new('component::recurrent')
        y=self.layer(x,h)
        torch.ops.profiler._record_function_exit._RecordFunction(token)
        return y


def instrument_graph(module):
    original_step=module.ExplicitStateStep
    class ScopedStep(original_step):
        def forward(self,erb,normalized,history,states):
            for (_,layer),state in zip(self.states,states):
                if isinstance(layer,module.PersistentGRU):layer.hidden=state
                else:layer.history=state
            e0,e1,e2,e3,embedding,c0,_=self.model.enc(erb,normalized)
            mask=self.model.erb_dec(embedding,e3,e2,e1,e0)
            target=history[-1-self.lookahead]
            token=torch.ops.profiler._record_function_enter_new('component::mask')
            masked=self.model.mask(torch.view_as_real(target)[None,None,None,:,:].clone(),mask)
            torch.ops.profiler._record_function_exit._RecordFunction(token)
            coeff=self.model.df_out_transform(self.model.df_dec(embedding,c0))
            token=torch.ops.profiler._record_function_enter_new('component::deep_filter_and_mix')
            coeff=torch.view_as_complex(coeff.contiguous())[0,:,0,:]
            window=history[-self.order-self.offset:history.shape[0]-self.offset if self.offset else None,:self.nb_df]
            enhanced=torch.view_as_complex(masked.contiguous())[0,0,0].clone()
            enhanced[:self.nb_df]=(window*coeff).sum(0)
            if self.model.post_filter:
                m=(enhanced.abs()/target.abs().add(1e-12)).clamp(1e-12,1)
                sine=m*torch.sin(torch.pi*m/2).clamp_min(1e-12)
                enhanced*=((1+self.model.post_filter_beta)/(1+self.model.post_filter_beta*m.div(sine).pow(2)))
            enhanced=target*self.dry+enhanced*(1-self.dry)
            torch.ops.profiler._record_function_exit._RecordFunction(token)
            updated=tuple(layer.hidden if isinstance(layer,module.PersistentGRU) else layer.history for _,layer in self.states)
            return enhanced,updated
    module.ExplicitStateStep=ScopedStep
    original_compile=module.DeepFilterStreamingDenoiser._compile_step
    def compile_scoped(self):
        def walk(parent):
            for name,child in list(parent.named_children()):
                if isinstance(child,module.GroupedFrameConv):setattr(parent,name,ScopedUnary(child,'component::grouped_convolution'))
                elif isinstance(child,nn.GRU):setattr(parent,name,ScopedGRU(child))
                else:walk(child)
        walk(self.model);module._graphs.clear();return original_compile(self)
    module.DeepFilterStreamingDenoiser._compile_step=compile_scoped


class ScopedObject:
    def __init__(self,target,methods):self.target=target;self.methods=methods
    def __getattr__(self,name):
        value=getattr(self.target,name)
        if name not in self.methods:return value
        def call(*args,**kwargs):
            with torch.profiler.record_function(self.methods[name]):return value(*args,**kwargs)
        return call


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',action='store_true');parser.add_argument('--label',required=True)
    parser.add_argument('--candidate-source',help='Trusted frozen source snapshot, only for reproducing a recorded rejected trial')
    parser.add_argument('--paired',action='store_true',help='Profile baseline then candidate in the same process with identical instrumentation')
    args=parser.parse_args(argv)
    if not args.label.replace('_','').isalnum():parser.error('Use a short alphanumeric output label')
    if args.paired:
        if args.baseline:parser.error('Paired mode includes the immutable baseline automatically')
        main(['--baseline','--label',args.label+'_before'])
        main(['--label',args.label+'_after']+(['--candidate-source',args.candidate_source] if args.candidate_source else []))
        return
    process=psutil.Process();old=process.cpu_affinity();core=min(old);process.cpu_affinity([core]);torch.set_num_threads(1)
    if args.baseline and args.candidate_source:parser.error('Choose baseline or a source snapshot')
    out=ROOT/'reports/streaming_cpu_pass';out.mkdir(exist_ok=True)
    if (out/(args.label+'_profile.json')).exists():parser.error('Preserve the existing profile; choose a new label')
    module=engine_module(BASE if args.baseline else None,source_file=args.candidate_source);instrument_graph(module)
    cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',max_chunk_samples=80,fail_safe=False)
    x=read_wav(ROOT/'samples/development_noisy.wav').samples;pcm=float_to_pcm(x);outputs=[]
    try:
        with StreamingSession(cfg,factory=lambda config:module.DeepFilterStreamingDenoiser()) as session:
            model=session.engine
            model.st=ScopedObject(model.st,{'analysis':'component::stft','synthesis':'component::synthesis'})
            original_features=model.features
            def features(*args):
                with torch.profiler.record_function('component::feature_normalization'):return original_features(*args)
            model.features=features
            original_spectral=model.spectral_step
            def spectral(*args):
                with torch.profiler.record_function('component::spectral_step'):return original_spectral(*args)
            model.spectral_step=spectral
            original_graph=model.graph
            class Graph:
                def __call__(self,*args):
                    with torch.profiler.record_function('component::neural_graph'):return original_graph(*args)
            model.graph=Graph()
            session.up=ScopedObject(session.up,{'process':'component::resampling'})
            session.down=ScopedObject(session.down,{'process':'component::resampling'})
            session.pre=ScopedObject(session.pre,{'process':'component::preprocessing'})
            chunks=[pcm[i:i+160] for i in range(0,len(pcm),160)]
            for chunk in chunks[:20]:outputs.append(session.process(chunk))
            started=time.perf_counter()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=False,profile_memory=False) as prof:
                for chunk in chunks[20:]:
                    with torch.profiler.record_function('component::full_stream_call'):outputs.append(session.process(chunk))
            elapsed=time.perf_counter()-started;outputs.append(session.flush())
        assert len(b''.join(outputs))==len(pcm)
        stats={event.key:{'total_us':event.cpu_time_total,'self_us':event.self_cpu_time_total,'count':event.count} for event in prof.key_averages()}
        names=['full_stream_call','resampling','preprocessing','stft','feature_normalization','spectral_step','neural_graph','grouped_convolution','recurrent','mask','deep_filter_and_mix','synthesis']
        components={name:stats.get('component::'+name,{'total_us':0,'self_us':0,'count':0}) for name in names}
        calls=components['full_stream_call']['count'];total=lambda name:components[name]['total_us']
        components['other_neural_graph']={'total_us':total('neural_graph')-sum(total(n) for n in ('grouped_convolution','recurrent','mask','deep_filter_and_mix')),'count':calls}
        components['spectral_python_and_tensor_preparation']={'total_us':total('spectral_step')-total('neural_graph'),'count':calls}
        components['other_python_pipeline_and_output']={'total_us':total('full_stream_call')-sum(total(n) for n in ('resampling','preprocessing','stft','feature_normalization','spectral_step','synthesis')),'count':calls}
        for value in components.values():value['mean_us_per_caller_chunk']=value['total_us']/calls
        report={'baseline_revision':BASE if args.baseline else None,'label':args.label,'date':'2026-12-04','cpu_affinity':[core],
            'process_id':os.getpid(),'engine_source_sha256':hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            'threads':torch.get_num_threads(),'torch':torch.__version__,'cuda':torch.version.cuda,'caller_chunk_ms':10,'warmup_calls':20,
            'components':components,'diagnostic_wall_seconds':elapsed,'rss_after_profile_bytes':process.memory_info().rss,
            'operators':stats,'exact_duration':True,'output_sha256':hashlib.sha256(b''.join(outputs)).hexdigest(),
            'scope':'Instrumented actual float32 one-frame graph with retained profiler scopes; warmup and EOS excluded from component counts. Profiler overhead affects these timings. Paired uninstrumented full streams establish performance; diagnostic residuals include Python, validation, mixing, copies and instrumentation, not pure interpreter time.'}
        (out/(args.label+'_profile.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({'label':args.label,'components':components},indent=2))
    finally:process.cpu_affinity(old)


if __name__=='__main__':main()
