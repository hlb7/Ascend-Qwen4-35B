"""Fuse checkpoint matrices on CPU before NPU transfer and NZ conversion."""
import torch,types
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb,ALL_ATTENTION_FUNCTIONS
def mlp(self,x):
 g,u=self.gate_up_proj(x).chunk(2,-1)
 return self.down_proj(self.act_fn(g)*u)
def attn(self,hidden_states,position_embeddings,attention_mask,past_key_values=None,**kwargs):
 shape=hidden_states.shape[:-1]; hs=(*shape,-1,self.head_dim)
 a,k,v=self.qkv_proj(hidden_states).split(self.m1_widths,dim=-1)
 a,g=a.reshape(*shape,-1,2*self.head_dim).chunk(2,dim=-1)
 a=self.q_norm(a.reshape(hs)).transpose(1,2);k=self.k_norm(k.reshape(hs)).transpose(1,2)
 v=v.reshape(hs).transpose(1,2)
 a,k=apply_rotary_pos_emb(a,k,*position_embeddings)
 if past_key_values is not None:k,v=past_key_values.update(k,v,self.layer_idx)
 call=ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,q.eager_attention_forward)
 o,w=call(self,a,k,v,attention_mask,dropout=0.0 if not self.training else self.attention_dropout,scaling=self.scaling,**kwargs)
 return self.o_proj(o.reshape(*shape,-1).contiguous()*torch.sigmoid(g.reshape(*shape,-1))),w
def install(root):
 counts={}
 for mod in [v for v in root.modules() if isinstance(v,(q.Qwen3_5MLP,q.Qwen3_5Attention,q.Qwen3_5GatedDeltaNet))]:
  if isinstance(mod,q.Qwen3_5MLP): names=['gate_proj','up_proj']; dest='gate_up_proj';fn=mlp
  elif isinstance(mod,q.Qwen3_5Attention):names=['q_proj','k_proj','v_proj'];dest='qkv_proj';fn=attn
  elif isinstance(mod,q.Qwen3_5GatedDeltaNet):names=['in_proj_qkv','in_proj_z','in_proj_b','in_proj_a'];dest='in_proj_all';fn=None
  else:continue
  layers=[getattr(mod,s) for s in names]; widths=tuple(m.out_features for m in layers);mod.m1_widths=widths
  # meta construction avoids a second full matrix allocation for initialization.
  m=torch.nn.Linear(layers[0].in_features,sum(widths),bias=layers[0].bias is not None,device='meta')
  assert all((v.bias is None)==(m.bias is None) for v in layers)
  m.weight=torch.nn.Parameter(torch.cat([v.weight for v in layers]),requires_grad=False)
  if m.bias is not None:m.bias=torch.nn.Parameter(torch.cat([v.bias for v in layers]),requires_grad=False)
  for s in names:delattr(mod,s)
  setattr(mod,dest,m);del layers
  if fn:mod.forward=types.MethodType(fn,mod)
  counts[dest]=counts.get(dest,0)+1
 print('[m1 fused]',counts,flush=True)
