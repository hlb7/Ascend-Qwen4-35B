"""Length-independent GE recurrence and QKV; each real row owns its exact-length eager KV."""
import time
import torch
import torchair
from .ge_decode_stage import StaticStageDecodeModule, _rotary
from .hybrid_slots import COUNTS, RowPool

class Tail(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj=layer.self_attn.o_proj
        self.norm=layer.post_attention_layernorm
        self.mlp=layer.mlp
    def forward(self, res, o, gate):
        h=res+self.proj(o*gate.sigmoid())
        return h+self.mlp(self.norm(h))

class Group(torch.nn.Module):
    def __init__(self,layers,prev,rd):
        super().__init__()
        self.delta=StaticStageDecodeModule(layers[:3],rd)
        self.norm=layers[3].input_layernorm
        self.attn=layers[3].self_attn
        self.post=Tail(prev) if prev is not None else None
        self.rd=rd
    def forward(self,h,o,g,c,s,cv,rv):
        if self.post is not None: h=self.post(h,o,g)
        h=self.delta(h,c,s,None,None,cv,rv,(),())[0]
        b,t=h.shape[:2]; m=self.attn
        a,k,v=m.qkv_proj(self.norm(h)).split(m.m1_widths,dim=-1)
        a,g=a.reshape(b,t,-1,2*m.head_dim).chunk(2,dim=-1)
        q=m.q_norm(a).transpose(1,2)
        k=m.k_norm(k.reshape(b,t,-1,m.head_dim)).transpose(1,2)
        return (h,_rotary(q,c,s,self.rd).contiguous(),_rotary(k,c,s,self.rd).contiguous(),
                v.reshape(b,t,-1,m.head_dim).transpose(1,2).contiguous(),g.reshape(b,t,-1).contiguous())

def tiled(q,k,v):
    heads,dim=k.shape[1],k.shape[-1]
    a=q.reshape(heads,-1,dim)
    p=((a@k[0].transpose(1,2))*dim**-.5).softmax(-1,dtype=torch.float32).to(q.dtype)
    return (p@v[0]).reshape(1,1,-1)

class Slot:
    def __init__(self,b,linear,first,opts):
        self.lin=linear
        self.cv=[torch.zeros((b,first.conv1d.weight.shape[0],first.conv_kernel_size),**opts) for _ in linear]
        self.rv=[torch.zeros((b,first.num_v_heads,first.head_k_dim,first.head_v_dim),**opts) for _ in linear]
    def load(self,r,cache):
        for i,c,v in zip(self.lin,self.cv,self.rv):
            layer=cache.layers[i]
            c[r:r+1].copy_(layer.conv_states); v[r:r+1].copy_(layer.recurrent_states)
    def store(self,r,cache):
        for i,c,v in zip(self.lin,self.cv,self.rv):
            layer=cache.layers[i]
            layer.conv_states.copy_(c[r:r+1]); layer.recurrent_states.copy_(v[r:r+1])
    def clear(self):
        for x in self.cv+self.rv: x.zero_()

def pad_rows(x,b):
    return x if x.shape[0]==b else torch.cat((x,x.new_zeros((b-x.shape[0],*x.shape[1:]))),0)

class Resident:
    def __init__(self,lm,rotary,config,device,record,buckets=(1,4,8,16),tail='eager',warm=True,counts=COUNTS,warm_buckets=None):
        # Group.forward is shared by four independently weighted segments per bucket.
        from torch._dynamo import config as dynamo_config
        limit = ('recompile_limit' if hasattr(dynamo_config, 'recompile_limit')
                 else 'cache_size_limit')
        setattr(dynamo_config, limit, max(getattr(dynamo_config, limit), 8 * len(buckets)))
        layers=list(lm.layers.values()); indices=[int(i) for i in lm.layers]
        self.lin=[i for i,x in zip(indices,layers) if x.layer_type=='linear_attention']
        self.full=[i for i,x in zip(indices,layers) if x.layer_type=='full_attention']
        assert len(self.lin)==12 and self.full==indices[3::4]
        self.opts=dict(device=device,dtype=torch.float16);self.record=record
        self.graphs={};self.count={};self.tail=Tail(layers[-1]).eval();self.tailmode=tail
        rd=int(rotary.inv_freq.numel()*2)
        self.pool=RowPool({b:[Slot(b,self.lin,layers[0].linear_attn,self.opts) for _ in range(counts[b])] for b in buckets})
        for b in buckets:
            mods=[Group(layers[i:i+4],layers[i-1] if i else None,rd).eval() for i in range(0,16,4)]
            if tail=='ge': mods.append(self.tail)
            self.count[b]=[0]*len(mods)
            graphs=[]
            for j,mod in enumerate(mods):
                cfg=torchair.CompilerConfig();cfg.mode='max-autotune'
                cfg.experimental_config.frozen_parameter=True
                cfg.experimental_config.keep_inference_input_mutations=True
                cfg.experimental_config.enable_ref_data=True
                def backend(gm,ex,b=b,j=j,be=torchair.get_npu_backend(compiler_config=cfg)):
                    self.count[b][j]+=1
                    record(dict(event='hybrid_compile',bucket=b,graph=j,count=self.count[b][j],time=time.time()))
                    return be(gm,ex)
                graphs.append(torch.compile(mod,backend=backend,fullgraph=True,dynamic=False))
            self.graphs[b]=graphs
            if warm and (warm_buckets is None or b in warm_buckets):
                from transformers.cache_utils import DynamicCache
                rows=[DynamicCache(config=config) for _ in range(b)]
                for row in rows:
                    for i in self.full:
                        row.layers[i].keys=torch.zeros((1,4,8,256),**self.opts)
                        row.layers[i].values=torch.zeros_like(row.layers[i].keys)
                h=torch.zeros((b,1,config.hidden_size),**self.opts)
                cs=rotary(h,torch.full((b,1),8,device=device))
                t=time.perf_counter()
                for slot in self.pool.slots[b].values():
                    self.body(b,slot,rows,h,*cs);slot.clear()
                torch.npu.synchronize()
                record(dict(event='hybrid_warm',batch=b,graphs=list(self.count[b]),seconds=time.perf_counter()-t))
    def flush(self,ids=None): self.pool.flush(ids)
    def run(self,ids,rows,h,c,s):
        b,slot,hit=self.pool.acquire(ids,rows)
        return self.body(b,slot,rows,h,c,s),b,hit
    def body(self,b,slot,rows,h,c,s):
        n=len(rows);h,c,s=(pad_rows(t,b).contiguous() for t in (h,c,s))
        o=h.new_zeros((b,1,24*256));g=torch.zeros_like(o)
        for j,idx in enumerate(self.full):
            h,q,k,v,g=self.graphs[b][j](h,o,g,c,s,slot.cv[3*j:3*j+3],slot.rv[3*j:3*j+3])
            outs=[]
            for r,row in enumerate(rows):
                layer=row.layers[idx]
                layer.keys=torch.cat((layer.keys,k[r:r+1]),2);layer.values=torch.cat((layer.values,v[r:r+1]),2)
                outs.append(tiled(q[r:r+1],layer.keys,layer.values))
            o=pad_rows(outs[0] if n==1 else torch.cat(outs,0),b)
            if n<b:
                # Avoid mutating GE outputs in place; isolate all dummy inputs for next graph.
                h=pad_rows(h[:n],b);g=pad_rows(g[:n],b)
                for x in slot.cv[3*j:3*j+3]+slot.rv[3*j:3*j+3]: x[n:].zero_()
        tail=self.graphs[b][4] if self.tailmode=='ge' else self.tail
        return tail(h.contiguous(),o.contiguous(),g.contiguous())[:n]
