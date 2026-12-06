"""Phase 3A-Fix post-norm / embedding-first contract; bounded causal prefill."""
import torch

def norm(x,m):
 y=x.float();return (y*torch.rsqrt(y.square().mean(-1,True)+1e-6)*(1+m.weight.float())).to(x.dtype)
def rotate(x,c,s,d):
 a=x[...,:d];a1,a2=a.chunk(2,-1)
 return torch.cat((a*c+torch.cat((-a2,a1),-1)*s,x[...,d:]),-1)
def attend(q,k,v,old,scale,tile=64):
 b,H,t,d=q.shape;kvh=k.shape[1];g=H//kvh;out=torch.empty_like(q);length=k.shape[2]
 assert length==old+t
 for lo in range(0,t,tile):
  n=min(tile,t-lo)
  # Trim future KV for every tile, then mask within the current tile.
  end=old+lo+n;ks=k[:,:,:end];vs=v[:,:,:end]
  a=q[:,:,lo:lo+n].reshape(b*kvh,g*n,d)
  z=(torch.bmm(a,ks.reshape(b*kvh,end,d).transpose(1,2))*scale).reshape(b,H,n,end)
  if n>1:
   cols=torch.arange(end,device=q.device);positions=old+lo+torch.arange(n,device=q.device)
   z=z.masked_fill(cols[None,:]>positions[:,None],torch.finfo(q.dtype).min)
  p=z.softmax(-1,dtype=torch.float32).to(q.dtype)
  out[:,:,lo:lo+n]=torch.bmm(p.reshape(b*kvh,g*n,end),vs.reshape(b*kvh,end,d)).reshape(b,H,n,d)
 return out.transpose(1,2).reshape(b,t,-1)
def batch(head,emb,logit,post_hidden,token_ids,positions,kv=None,score=False):
 b,t=token_ids.shape
 assert b==1 and t<=512 and post_hidden.shape[:2]==(b,t) and positions.shape==(b,t)
 e=emb(token_ids)
 h=head.fc(torch.cat((norm(e,head.pre_fc_norm_embedding),norm(post_hidden,head.pre_fc_norm_hidden)),-1))
 layer=head.layer;a=layer.self_attn;x=norm(h,layer.input_layernorm)
 if not score:
  # One MTP layer: later attention/MLP outputs cannot affect its pre-attention K/V.
  k=norm(a.k_proj(x).reshape(b,t,-1,a.head_dim),a.k_norm).transpose(1,2)
  v=a.v_proj(x).reshape(b,t,-1,a.head_dim).transpose(1,2)
  f=positions.float().unsqueeze(-1)*a.inv_freq.float();f=torch.cat((f,f),-1)[:,None]
  k=rotate(k,f.cos().to(k.dtype),f.sin().to(k.dtype),a.rope_dim)
  if kv is not None:k=torch.cat((kv[0],k),2);v=torch.cat((kv[1],v),2)
  return None,(k,v),None
 q,g=a.q_proj(x).reshape(b,t,-1,2*a.head_dim).chunk(2,-1)
 q=norm(q,a.q_norm).transpose(1,2);k=norm(a.k_proj(x).reshape(b,t,-1,a.head_dim),a.k_norm).transpose(1,2)
 v=a.v_proj(x).reshape(b,t,-1,a.head_dim).transpose(1,2)
 f=positions.float().unsqueeze(-1)*a.inv_freq.float();f=torch.cat((f,f),-1)[:,None]
 c,s=f.cos().to(q.dtype),f.sin().to(q.dtype)
 q=rotate(q,c,s,a.rope_dim);k=rotate(k,c,s,a.rope_dim)
 old=0 if kv is None else kv[0].shape[2]
 if kv is not None:k=torch.cat((kv[0],k),2);v=torch.cat((kv[1],v),2)
 o=attend(q,k,v,old,a.scaling)
 x=h+a.o_proj(o*g.reshape(b,t,-1).sigmoid());hh=x+layer.mlp(norm(x,layer.post_attention_layernorm))
 return hh,(k,v),logit(norm(hh,head.norm)) if score else None
