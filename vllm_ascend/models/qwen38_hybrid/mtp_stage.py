"""MTP draft head and singleton target verification with exact-length attention."""

import time

import torch
import torchair

from .agent_hybrid import Group, Slot, Tail, _rotary
from .delta_t2 import Multi


class VerifySegment(Group):
    def __init__(self, layers, previous, rotary_dim):
        super().__init__(layers, previous, rotary_dim)
        self.delta = Multi(layers[:3], rotary_dim).eval()

    def forward(self, hidden, attended, gate, cos, sin, conv, recurrent):
        if self.post is not None:
            hidden = self.post(hidden, attended, gate)
        hidden, conv_states, rec_states = self.delta(
            hidden, cos, sin, None, None, conv, recurrent, (), ())
        attn = self.attn
        width = hidden.shape[1]
        qg, keys, values = attn.qkv_proj(self.norm(hidden)).split(attn.m1_widths, dim=-1)
        query, gate = qg.reshape(1, width, -1, 2 * attn.head_dim).chunk(2, dim=-1)
        query = attn.q_norm(query).transpose(1, 2)
        keys = attn.k_norm(keys.reshape(1, width, -1, attn.head_dim)).transpose(1, 2)
        values = values.reshape(1, width, -1, attn.head_dim).transpose(1, 2).contiguous()
        return (hidden, _rotary(query, cos, sin, self.rd).contiguous(),
                _rotary(keys, cos, sin, self.rd).contiguous(), values,
                gate.reshape(1, width, -1).contiguous(), conv_states, rec_states)


def causal_attention(query, keys, values, mask):
    heads, dim = keys.shape[1], keys.shape[-1]
    width = query.shape[2]
    groups = query.shape[1] // heads
    scores = (query.reshape(heads, groups * width, dim) @ keys[0].transpose(1, 2)) * dim ** -.5
    probs = (scores.view(heads, groups, width, -1) + mask).softmax(-1, dtype=torch.float32)
    result = probs.to(query.dtype).reshape(heads, groups * width, -1) @ values[0]
    return result.view(1, heads * groups, width, dim).transpose(1, 2).reshape(1, width, -1)


class Verify:
    def __init__(self, lm, rotary, device, record, compile_tail=False, width=2):
        layers = list(lm.layers.values())
        indices = list(map(int, lm.layers))
        linear = [index for index, layer in zip(indices, layers)
                  if layer.layer_type == "linear_attention"]
        self.full = indices[3::4]
        self.width = width
        offsets = torch.arange(width, device=device)
        self.future_positions = offsets[None, :] > offsets[:, None]
        self.attention_size = layers[3].self_attn.o_proj.in_features
        self.slot = Slot(1, linear, layers[0].linear_attn,
                         dict(device=device, dtype=torch.float16))
        self.graphs = []
        self.tail = Tail(layers[-1]).eval()
        rotary_dim = int(rotary.inv_freq.numel() * 2)
        for index in range(len(self.full)):
            config = torchair.CompilerConfig()
            config.mode = "max-autotune"
            config.experimental_config.frozen_parameter = True
            config.experimental_config.keep_inference_input_mutations = True
            config.experimental_config.enable_ref_data = True

            def compile_graph(gm, args, index=index,
                              backend=torchair.get_npu_backend(compiler_config=config)):
                record(dict(event="mtp_compile", graph=index, width=width, time=time.time()))
                return backend(gm, args)

            start = 4 * index
            module = VerifySegment(layers[start:start + 4],
                                   layers[start - 1] if start else None, rotary_dim).eval()
            self.graphs.append(torch.compile(module, backend=compile_graph,
                                             fullgraph=True, dynamic=False))
        if compile_tail:
            config = torchair.CompilerConfig()
            config.mode = "max-autotune"
            config.experimental_config.frozen_parameter = True
            backend = torchair.get_npu_backend(compiler_config=config)
            self.tail = torch.compile(self.tail, backend=backend, fullgraph=True, dynamic=False)

        hidden_size = layers[0].input_layernorm.weight.numel()
        hidden = torch.zeros((1, width, hidden_size), device=device, dtype=torch.float16)
        positions = torch.arange(8, 8 + width, device=device)[None]
        cos, sin = rotary(hidden, positions)
        attn = layers[3].self_attn
        shape = (1, attn.m1_widths[1] // attn.head_dim, 8, attn.head_dim)
        keys = [hidden.new_zeros(shape) for _ in self.full]
        self.compute(hidden, cos, sin, keys, [torch.zeros_like(key) for key in keys])
        torch.npu.synchronize()
        self.slot.clear()

    def compute(self, hidden, cos, sin, past_keys, past_values):
        width = self.width
        total = past_keys[0].shape[2] + width
        mask = hidden.new_zeros((width, total))
        if width == 2:
            mask[0, -1] = torch.finfo(hidden.dtype).min
        else:
            mask[:, -width:].masked_fill_(self.future_positions, torch.finfo(hidden.dtype).min)
        attended = hidden.new_zeros((1, width, self.attention_size))
        gate = torch.zeros_like(attended)
        cos, sin = cos.contiguous(), sin.contiguous()
        conv_states, rec_states, keys, values = [], [], [], []
        for index, graph in enumerate(self.graphs):
            slots = slice(3 * index, 3 * index + 3)
            hidden, query, key, value, gate, conv, recurrent = graph(
                hidden, attended, gate, cos, sin, self.slot.cv[slots], self.slot.rv[slots])
            keys.append(torch.cat((past_keys[index], key), dim=2))
            values.append(torch.cat((past_values[index], value), dim=2))
            attended = causal_attention(query, keys[-1], values[-1], mask)
            conv_states.extend(conv)
            rec_states.extend(recurrent)
        # Each layer returns its snapshots in prefix order, excluding the full width.
        checkpoints = [(conv_states[prefix::width - 1], rec_states[prefix::width - 1])
                       for prefix in range(width - 1)]
        return self.tail(hidden, attended, gate), checkpoints, keys, values


class Draft:
 def __init__(self,model,lm,project,dev):
  from pathlib import Path
  import json
  from safetensors import safe_open
  from transformers import AutoConfig
  from .mtp_head import MTPHead
  from .head_long import batch
  r=Path(model);cfg=AutoConfig.from_pretrained(r,local_files_only=True).text_config
  idx=json.loads((r/'model.safetensors.index.json').read_text())['weight_map']
  def get(k):
   with safe_open(str(r/idx[k]),framework='pt',device='cpu') as f:return f.get_tensor(k)
  sd={k:get(k) for k in idx if k.startswith('mtp.')};assert len(sd)==15
  self.head=MTPHead(None,sd,cfg);freq=self.head.layer.self_attn.inv_freq.clone()
  self.head.half().to(dev).eval();self.head.layer.self_attn.inv_freq=freq.to(dev)
  self.emb=torch.nn.Embedding.from_pretrained(get('model.language_model.embed_tokens.weight').half().to(dev),freeze=True)
  self.score=project;self.batch=batch;self.db={};self.work={};self.dev=dev;self.norm=lm.norm
 def release(self,ids):
  for rid in ids:self.db.pop(rid,None);self.work.pop(rid,None)
 def f(self,h,i,pos,kv,score=False):
  return self.batch(self.head,self.emb,self.score,h,i,pos,kv,score)
 def prefix(self,rid,past,ids,h):
  if past and rid not in self.db:return
  t=h.shape[1];post=self.norm(h);last=self.norm(h[:,-1:]).contiguous()
  if past:
   kv,prev,z=self.db[rid];assert z==past
   x=torch.cat((prev,post[:,:-1]),1);at=past
  else:
   kv=None;x=post[:,:-1];ids=ids[:,1:];at=1
  width=x.shape[1]
  # Bound temporary attention/allocator footprint with short query tiles.
  for j in range(0,width,512):
   m=min(width,j+512);_,kv,_=self.f(x[:,j:m],ids[:,j:m],torch.arange(at+j,at+m,device=self.dev)[None],kv)
  if width and torch.npu.memory_reserved(self.dev)-torch.npu.memory_allocated(self.dev)>768*2**20:torch.npu.empty_cache()
  self.db[rid]=(kv,last,past+t)
 def propose(self,rid,token):
  if rid not in self.db:return None
  kv,h,n=self.db[rid];_,valid,z=self.f(h,torch.tensor([[token]],device=self.dev),torch.tensor([[n]],device=self.dev),kv,True)
  p=int(z.argmax().item());self.work[rid]=valid;return p
 def propose_many(self, rid, token, count):
  kv, hidden, position = self.db[rid]
  proposals = []
  for offset in range(count):
   ids = torch.tensor([[token]], device=self.dev)
   positions = torch.tensor([[position + offset]], device=self.dev)
   hidden, kv, logits = self.f(hidden, ids, positions, kv, True)
   if offset == 0:
    self.work[rid] = kv
   token = int(logits.argmax().item())
   proposals.append(token)
  return proposals

 def after(self, rid, hidden, accepted_tokens):
  kv = self.work.pop(rid)
  _, _, position = self.db[rid]
  accepted = len(accepted_tokens)
  post = self.norm(hidden[:, :accepted + 1])
  if accepted:
   ids = torch.tensor([accepted_tokens], device=self.dev)
   positions = torch.arange(position + 1, position + accepted + 1, device=self.dev)[None]
   _, kv, _ = self.f(post[:, :accepted], ids, positions, kv)
  self.db[rid] = (kv, post[:, accepted:accepted + 1].contiguous(), position + 1 + accepted)
