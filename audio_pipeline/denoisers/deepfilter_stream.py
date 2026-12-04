"""Actual incremental DeepFilterNet3 CPU inference, not chunk-wise file enhancement.

Uses unchanged supplier weights and DeepFilterNet0.5.6 modules (MIT/Apache2,
Hendrik Schroeter and contributors). Temporal convolutions and GRUs retain
bounded state; libDF retains its STFT/ISTFT buffers. No accumulated replay.
"""
from collections import deque,OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .base import Denoiser
from ..exceptions import AudioError,ModelUnavailable
from evaluation.supplier_model import ROOT,SupplierFileModel,safe_state_dict,sha,supplier_source,_loader_lock

_graphs=OrderedDict()


class GroupedFrameConv(nn.Module):
    """Same float32 grouped convolution without per-group tiny-conv dispatch.

    Retains original weights, bias, stride, dilation and padding. The input
    window is bounded by the preceding temporal cache; no clip replay occurs.
    """
    def __init__(self,conv):
        super().__init__();self.weight=conv.weight;self.bias=conv.bias
        self.groups=conv.groups;self.in_channels=conv.in_channels;self.out_channels=conv.out_channels
        self.kernel=conv.kernel_size;self.stride=conv.stride;self.padding=conv.padding;self.dilation=conv.dilation

    def forward(self,x):
        pt,pf=self.padding
        x=F.pad(x,(pf,pf,pt,pt))
        kt,kf=self.kernel;dt,df=self.dilation;st,sf=self.stride
        patches=x.unfold(2,(kt-1)*dt+1,st).unfold(3,(kf-1)*df+1,sf)[...,::dt,::df]
        b,c,t,f,_,_=patches.shape
        patches=patches.reshape(b,self.groups,self.in_channels//self.groups,t,f,kt,kf)
        # One batched matrix operation per grouped convolution. This avoids a
        # broadcast product/reduction temporary and einsum dispatch per frame.
        matrix=patches.permute(0,1,3,4,2,5,6).reshape(b,self.groups,t*f,-1)
        kernel=self.weight.reshape(self.groups,self.out_channels//self.groups,-1).transpose(1,2)
        output=torch.matmul(matrix,kernel).permute(0,1,3,2).reshape(b,self.out_channels,t,f)
        if self.bias is not None:output=output+self.bias[None,:,None,None]
        return output


class GroupedFrameLinear(nn.Module):
    def __init__(self,original):
        super().__init__();self.weight=original.weight;self.groups=original.groups
        self.in_group=original.input_size//original.groups;self.output_size=original.hidden_size
    def forward(self,x):
        b,t,_=x.shape
        grouped=x.reshape(b*t,self.groups,self.in_group).transpose(0,1)
        return torch.bmm(grouped,self.weight).transpose(0,1).reshape(b,t,self.output_size)


def vectorize_grouped_convolutions(module):
    from df.modules import GroupedLinearEinsum
    for name,child in list(module.named_children()):
        if isinstance(child,nn.Conv2d) and child.groups>1:setattr(module,name,GroupedFrameConv(child))
        elif isinstance(child,GroupedLinearEinsum):setattr(module,name,GroupedFrameLinear(child))
        else:vectorize_grouped_convolutions(child)


class TemporalConv(nn.Module):
    def __init__(self,original):
        super().__init__()
        layers=list(original.children())
        pad=layers.pop(0)
        if not isinstance(pad,nn.ConstantPad2d) or tuple(pad.padding[:2])!=(0,0) or pad.padding[3]!=0:
            raise ModelUnavailable('Unsupported noncausal temporal convolution contract')
        self.history_frames=pad.padding[2]
        self.layers=nn.Sequential(*layers)
        self.history=None

    def forward(self,x):
        if not torch.jit.is_tracing() and x.shape[2]!=1:raise AudioError('Streaming convolution requires exactly one spectral frame')
        if self.history is None:self.history=torch.zeros((*x.shape[:2],self.history_frames,x.shape[3]),dtype=x.dtype,device=x.device)
        joined=torch.cat((self.history,x),dim=2)
        self.history=joined[:,:,-self.history_frames:,:].clone()
        return self.layers(joined)

    def reset(self):self.history=None


class PersistentGRU(nn.Module):
    def __init__(self,original):
        super().__init__();self.layer=original;self.hidden=None
    def forward(self,x,h=None):
        output,self.hidden=self.layer(x,self.hidden)
        self.hidden=self.hidden.detach()
        return output,self.hidden
    def reset(self):self.hidden=None


class ExplicitStateStep(nn.Module):
    """Pure one-frame neural graph: every temporal tensor is input and output.

    Traced only from the already restricted-loaded local model. The graph is
    never loaded from a pickle or downloaded, and contains no session state.
    """
    def __init__(self,model,states,nb_df,lookahead,df_lookahead,order,attenuation_db):
        super().__init__();self.model=model;self.states=states;self.nb_df=nb_df
        self.lookahead=lookahead;self.offset=lookahead-df_lookahead;self.order=order
        self.dry=10**(-attenuation_db/20) if attenuation_db else 0.

    def forward(self,erb,normalized,history,states):
        for (_,module),state in zip(self.states,states):
            if isinstance(module,PersistentGRU):module.hidden=state
            else:module.history=state
        e0,e1,e2,e3,embedding,c0,_=self.model.enc(erb,normalized)
        mask=self.model.erb_dec(embedding,e3,e2,e1,e0)
        target=history[-1-self.lookahead]
        masked=self.model.mask(torch.view_as_real(target)[None,None,None,:,:].clone(),mask)
        coeff=self.model.df_out_transform(self.model.df_dec(embedding,c0))
        coeff=torch.view_as_complex(coeff.contiguous())[0,:,0,:]
        window=history[-self.order-self.offset:history.shape[0]-self.offset if self.offset else None,:self.nb_df]
        filtered=(window*coeff).sum(0)
        enhanced=torch.view_as_complex(masked.contiguous())[0,0,0].clone();enhanced[:self.nb_df]=filtered
        if self.model.post_filter:
            m=(enhanced.abs()/target.abs().add(1e-12)).clamp(1e-12,1)
            sine=m*torch.sin(torch.pi*m/2).clamp_min(1e-12)
            enhanced*=((1+self.model.post_filter_beta)/(1+self.model.post_filter_beta*m.div(sine).pow(2)))
        enhanced=target*self.dry+enhanced*(1-self.dry)
        updated=tuple(module.hidden if isinstance(module,PersistentGRU) else module.history for _,module in self.states)
        return enhanced,updated


def replace_stateful_modules(model):
    from df.modules import Conv2dNormAct,ConvTranspose2dNormAct,SqueezedGRU_S
    states=[]
    def visit(module,prefix=''):
        for name,child in list(module.named_children()):
            full=prefix+'.'+name if prefix else name
            replacement=None
            if isinstance(child,SqueezedGRU_S):replacement=PersistentGRU(child)
            elif isinstance(child,Conv2dNormAct) and isinstance(next(iter(child.children())),nn.ConstantPad2d):replacement=TemporalConv(child)
            elif isinstance(child,ConvTranspose2dNormAct):
                conv=next(c for c in child.children() if isinstance(c,nn.ConvTranspose2d))
                if conv.kernel_size[0]!=1:raise ModelUnavailable('Temporal transpose-convolution cache needs a separately verified adapter')
            if replacement is not None:
                setattr(module,name,replacement);states.append((full,replacement))
            else:visit(child,full)
    visit(model)
    return states


def load_bundle(folder):
    """Current ft_v1 or an explicitly hash-declared future checkpoint, same interface."""
    folder=Path(folder).resolve();manifest=folder/'streaming-model.json'
    if not folder.is_relative_to((ROOT/'models/experiments').resolve()):
        raise ModelUnavailable('Use an isolated models/experiments bundle')
    if not manifest.exists():
        original=SupplierFileModel(folder)
        return original.model,original.st,original.metadata()
    if manifest.stat().st_size>65536:raise ModelUnavailable('Streaming manifest too large')
    spec=json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(spec,dict) or any(not isinstance(spec.get(k),str) for k in ('checkpoint','checkpoint_sha256','config_sha256')):
        raise ModelUnavailable('Invalid streaming bundle declaration')
    if len(spec['checkpoint'])>512 or any(len(spec[k])!=64 or any(c not in '0123456789abcdef' for c in spec[k]) for k in ('checkpoint_sha256','config_sha256')):
        raise ModelUnavailable('Invalid streaming bundle path/hash')
    checkpoint=(folder/spec['checkpoint']).resolve()
    cfg=(folder/'config.ini').resolve()
    if (not checkpoint.is_relative_to(folder) or not cfg.is_relative_to(folder) or checkpoint.stat().st_size>100_000_000 or cfg.stat().st_size>65536
        or sha(checkpoint)!=spec['checkpoint_sha256'] or sha(cfg)!=spec['config_sha256']):
        raise ModelUnavailable('Future checkpoint/config integrity failed')
    state=safe_state_dict(checkpoint);supplier_source()
    from df.enhance import init_df
    model,st,_=init_df(str(folder),epoch='none',log_file=None,log_level='WARNING')
    model.load_state_dict({k.replace('clc','df'):v for k,v in state.items()},strict=True);model=model.to('cpu').eval()
    return model,st,{'name':spec.get('version','future-declared-checkpoint'),'checkpoint_sha256':spec['checkpoint_sha256'],
                    'config_sha256':spec['config_sha256'],'future_manifest':True,'accepted':False,'commercial_approval':False}


class DeepFilterStreamingDenoiser(Denoiser):
    name='deepfilter_ft_v1_streaming';version='incremental-pytorch-v1';neural=True
    sample_rate=48000;frame_size=480
    delay_status='STFT overlap plus retained model lookahead; actual native alignment and causal output must be measured'

    def __init__(self,path=None,attenuation_db=10,backend='torchscript'):
        if attenuation_db is not None and (not np.isfinite(attenuation_db) or attenuation_db<0):
            raise AudioError('Attenuation must be finite nonnegative dB or None')
        with _loader_lock:
            self.model,self.st,self.source=load_bundle(path or ROOT/'models/experiments/ft_v1_la2')
            from df.deepfilternet3 import ModelParams
            from df.utils import get_norm_alpha
            p=ModelParams()
            self.alpha=np.float32(get_norm_alpha(False))
        self.lookahead=p.conv_lookahead;self.df_lookahead=p.df_lookahead
        self.order=p.df_order;self.nb_df=p.nb_df;self.nb_erb=p.nb_erb
        self.sample_rate=self.st.sr();self.frame_size=self.st.hop_size();self.fft_size=self.st.fft_size()
        if self.sample_rate!=48000 or self.fft_size!=2*self.frame_size or self.lookahead<self.df_lookahead:
            raise ModelUnavailable('Unsupported STFT/model scheduling contract')
        self.delay_samples=self.fft_size-self.frame_size+self.lookahead*self.frame_size
        if self.order<self.df_lookahead+1 or self.lookahead<0 or p.lsnr_dropout or not self.model.run_df or not self.model.run_erb:
            raise ModelUnavailable('Unsupported deep-filter scheduling or conditional inference')
        self.attenuation_db=attenuation_db
        self.states=replace_stateful_modules(self.model)
        if backend not in ('eager','torchscript'):raise AudioError('Unknown streaming backend')
        self.backend=backend;self.graph=None
        if backend=='torchscript':vectorize_grouped_convolutions(self.model)
        self.widths=self.st.erb_widths();self.model.eval();self.reset()
        if backend=='torchscript':self._compile_step()

    @torch.inference_mode()
    def _compile_step(self):
        key=(self.source['checkpoint_sha256'],self.source['config_sha256'],self.attenuation_db)
        with _loader_lock:
            if key in _graphs:
                self.graph,self.state_shapes=_graphs[key];_graphs.move_to_end(key);return
            # Allocate shapes with one real neural step; reset all resulting
            # state after graph construction, before any caller audio is read.
            for _ in range(self.lookahead+1):self.process_frame(np.zeros(self.frame_size,np.float32))
            states=tuple((s.hidden if isinstance(s,PersistentGRU) else s.history).clone() for _,s in self.states)
            self.state_shapes=tuple(tuple(s.shape) for s in states)
            graph=ExplicitStateStep(self.model,self.states,self.nb_df,self.lookahead,self.df_lookahead,self.order,self.attenuation_db).eval()
            example=(torch.zeros(1,1,1,self.nb_erb),torch.zeros(1,2,1,self.nb_df),torch.zeros(len(self.history),self.fft_size//2+1,dtype=torch.complex64),states)
            traced=torch.jit.trace(graph,example,check_trace=True)
            self.graph=torch.jit.freeze(traced.eval())
            _graphs[key]=(self.graph,self.state_shapes)
            while len(_graphs)>2:_graphs.popitem(last=False)
            self.reset()

    def _state_tensors(self):
        # Shapes derive from the one-frame trace, never from clip length.
        if any((s.hidden if isinstance(s,PersistentGRU) else s.history) is None for _,s in self.states):
            for (_,s),shape in zip(self.states,self.state_shapes):
                if isinstance(s,PersistentGRU):
                    s.hidden=torch.zeros(shape)
                else:s.history=torch.zeros(shape)
        return tuple(s.hidden if isinstance(s,PersistentGRU) else s.history for _,s in self.states)

    def reset(self):
        import libdf
        self.st.reset()
        self.erb_mean=np.linspace(-60.,-90.,self.nb_erb,dtype=np.float32)
        self.spec_mean=libdf.unit_norm_init(self.nb_df).reshape(-1).copy()
        self.history=deque([np.zeros(self.fft_size//2+1,np.complex64) for _ in range(self.order+self.lookahead-self.df_lookahead)],maxlen=self.order+self.lookahead-self.df_lookahead)
        for _,state in self.states:state.reset()
        self.frame_index=-1;self.target_index=-1;self.closed=False;self.analysis_stop=None

    def begin_flush(self,remaining_native_samples=0):
        """Declare EOS once, including bounded upstream FIR tail and partial frame.

        Analyze the remaining samples and two zero hops like official enhance;
        then supply normalized-zero features for the model's retained lookahead.
        No previously processed audio is submitted again.
        """
        if self.closed or self.analysis_stop is not None:raise AudioError('EOS already declared or stream closed')
        if not isinstance(remaining_native_samples,int) or remaining_native_samples<0:
            raise AudioError('Invalid finite native tail length')
        self.analysis_stop=self.frame_index+1+(remaining_native_samples+self.frame_size-1)//self.frame_size+2

    def features(self,spectrum):
        import libdf
        bands=libdf.erb(spectrum.reshape(1,1,-1),self.widths).reshape(-1).copy()
        self.erb_mean=bands*(np.float32(1)-self.alpha)+self.erb_mean*self.alpha
        erb=(bands-self.erb_mean)/np.float32(40)
        low=spectrum[:self.nb_df]
        self.spec_mean=np.abs(low)*(np.float32(1)-self.alpha)+self.spec_mean*self.alpha
        spec=low/np.sqrt(self.spec_mean)
        return erb.astype(np.float32),spec.astype(np.complex64)

    @torch.inference_mode()
    def spectral_step(self,spectrum,erb,normalized):
        """One actual neural step at target=current-convolution-lookahead."""
        self.history.append(spectrum.copy());self.frame_index+=1
        if self.frame_index<self.lookahead:return None
        target=self.history[-1-self.lookahead].copy()
        e=torch.from_numpy(erb.reshape(1,1,1,-1))
        c=torch.view_as_real(torch.from_numpy(normalized)).permute(1,0)[None,:,None,:]
        if self.graph is not None:
            enhanced,states=self.graph(e,c,torch.from_numpy(np.stack(self.history)),self._state_tensors())
            for (_,module),state in zip(self.states,states):
                if isinstance(module,PersistentGRU):module.hidden=state
                else:module.history=state
            self.target_index+=1
            return enhanced.numpy().copy()
        e0,e1,e2,e3,embedding,c0,lsnr=self.model.enc(e,c)
        mask=self.model.erb_dec(embedding,e3,e2,e1,e0)
        target_tensor=torch.view_as_real(torch.from_numpy(target))[None,None,None,:,:]
        masked=self.model.mask(target_tensor.clone(),mask)
        coeff=self.model.df_out_transform(self.model.df_dec(embedding,c0))
        coeff=torch.view_as_complex(coeff.contiguous())[0,:,0,:]
        offset=self.lookahead-self.df_lookahead
        history=list(self.history)
        window=history[-self.order-offset:len(history)-offset if offset else None]
        filtered=(torch.from_numpy(np.stack(window)[:,:self.nb_df])*coeff).sum(0)
        enhanced=torch.view_as_complex(masked.contiguous())[0,0,0].clone();enhanced[:self.nb_df]=filtered
        if self.model.post_filter:
            original=torch.from_numpy(target);m=(enhanced.abs()/original.abs().add(1e-12)).clamp(1e-12,1)
            sine=m*torch.sin(torch.pi*m/2).clamp_min(1e-12)
            enhanced*=((1+self.model.post_filter_beta)/(1+self.model.post_filter_beta*m.div(sine).pow(2)))
        if self.attenuation_db is not None and abs(self.attenuation_db)>0:
            dry=10**(-abs(self.attenuation_db)/20);enhanced=torch.from_numpy(target)*dry+enhanced*(1-dry)
        self.target_index+=1
        return enhanced.numpy().copy()

    def process_frame(self,frame):
        x=np.asarray(frame,dtype=np.float32)
        if self.closed or x.shape!=(self.frame_size,) or not np.isfinite(x).all():raise AudioError('One finite open native frame required')
        if self.analysis_stop is not None and self.frame_index+1>=self.analysis_stop:
            spectrum=np.zeros(self.fft_size//2+1,np.complex64)
            erb=np.zeros(self.nb_erb,np.float32);spec=np.zeros(self.nb_df,np.complex64)
        else:
            spectrum=self.st.analysis(x.reshape(1,-1),reset=False)[0,0].copy()
            erb,spec=self.features(spectrum)
        enhanced=self.spectral_step(spectrum,erb,spec)
        if enhanced is None:return np.zeros(self.frame_size,np.float32)
        return self.st.synthesis(enhanced.reshape(1,1,-1).copy(),reset=False)[0].copy()

    def state_summary(self):
        return {'frames':self.frame_index+1,'target_frames':self.target_index+1,
                'spectral_history_frames':len(self.history),'spectral_history_limit':self.history.maxlen,
                'recurrent_and_conv_states':{name:(list(s.hidden.shape) if isinstance(s,PersistentGRU) and s.hidden is not None else
                    list(s.history.shape) if isinstance(s,TemporalConv) and s.history is not None else None) for name,s in self.states},
                'feature_normalization':{'erb':len(self.erb_mean),'spec':len(self.spec_mean)},'stft':'libDFanalysis(reset=False), synthesis(reset=False)',
                'history_policy':'Fixed-size convolution, GRU, spectral and normalization state; never accumulated audio replay'}

    def get_metadata(self):
        return {**super().get_metadata(),'source':self.source,'lookahead_frames':self.lookahead,'df_lookahead_frames':self.df_lookahead,
                'analysis_window_ms':1000*self.fft_size/self.sample_rate,'attenuation_db':self.attenuation_db,
                'supplier_algorithmic_estimate_ms':1000*(self.fft_size+self.lookahead*self.frame_size)/self.sample_rate,
                'backend':self.backend,'cpu_optimization':'Float32 vectorized grouped convolution/linear and pure one-frame TorchScript graph; no quantization',
                'graph_state_contract':'Explicit bounded temporal tensor inputs/outputs; shared graph contains immutable weights only',
                'state':self.state_summary(),'streaming':True,'development_only':True,'accepted':False,'commercial_approval':False,
                'flush_policy':'Finite upstream tail, partial frame, two STFT zero hops, then normalized-zero lookahead features'}

    def close(self):
        self.closed=True
        for _,state in self.states:state.reset()
        self.history.clear()
