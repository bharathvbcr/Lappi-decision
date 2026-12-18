import json,struct,sys
import numpy as np
def hdr(p):
    f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));h.pop('__metadata__',None);return f,8+n,h
def get(p,name):
    f,base,h=hdr(p);e=h[name];s,t=e['data_offsets'];f.seek(base+s);b=f.read(t-s)
    if e['dtype']=='BF16': return (np.frombuffer(b,dtype='<u2').astype(np.uint32)<<16).view(np.float32).reshape(e['shape']), np.frombuffer(b,dtype='<u2')
    return np.frombuffer(b,dtype='<f4').reshape(e['shape']), None
def rne(x32):
    u=x32.view(np.uint32).astype(np.uint64); lsb=(u>>16)&1; return ((u+0x7FFF+lsb)>>16).astype(np.uint16)
base,ad,mer=sys.argv[1],sys.argv[2],sys.argv[3]
out={}
for mod in ['layers.0.linear_attn.in_proj_qkv','layers.3.self_attn.q_proj','layers.23.mlp.down_proj']:
    W,_=get(base,'model.language_model.'+mod+'.weight'); A,_=get(ad,mod+'.lora_A.weight'); B,_=get(ad,mod+'.lora_B.weight')
    exact=(W.astype(np.float64)+ (16/16)*(B.astype(np.float64)@A.astype(np.float64))).astype(np.float32)
    want=rne(exact); _,got=get(mer,'model.language_model.'+mod+'.weight')
    out[mod]={'elements':int(want.size),'bit_mismatches':int((want!=got).sum())}
print(json.dumps(out))
