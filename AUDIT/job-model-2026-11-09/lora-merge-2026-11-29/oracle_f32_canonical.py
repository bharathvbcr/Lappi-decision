import json,struct,sys
import numpy as np
def hdr(p):
    f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n));h.pop('__metadata__',None);return f,8+n,h
B_,A_,M_=[hdr(p) for p in sys.argv[1:4]]
def get(t,name):
    f,base,h=t;e=h[name];s,u=e['data_offsets'];f.seek(base+s);b=f.read(u-s)
    if e['dtype']=='BF16': return np.frombuffer(b,dtype='<u2')
    return np.frombuffer(b,dtype='<f4').reshape(e['shape'])
def rne(x32):
    u=x32.view(np.uint32).astype(np.uint64); lsb=(u>>16)&1; return ((u+0x7FFF+lsb)>>16).astype(np.uint16)
mods=sorted({k[:-len('.lora_A.weight')] for k in A_[2] if k.endswith('.lora_A.weight')})
tot=0;mis=0;bad=[];num=0.0;den=0.0
for mod in mods:
    wn='model.language_model.'+mod+'.weight'; wb=get(B_,wn); sh=B_[2][wn]['shape']
    W=(wb.astype(np.uint32)<<16).view(np.float32).reshape(sh).astype(np.float64)
    A=get(A_,mod+'.lora_A.weight').astype(np.float64); Bm=get(A_,mod+'.lora_B.weight').astype(np.float64)
    D=1.0*(Bm@A); D32=(get(A_,mod+'.lora_B.weight')@get(A_,mod+'.lora_A.weight')).astype(np.float32); want=rne((W.astype(np.float32)+D32*np.float32(1.0)).astype(np.float32)).ravel(); got=get(M_,wn)
    m=int((want!=got).sum()); tot+=want.size; mis+=m
    if m: bad.append([mod,m])
    kept=((got.astype(np.uint32)<<16).view(np.float32).astype(np.float64)-W.ravel())
    num+=float(((kept-D.ravel())**2).sum()); den+=float((D**2).sum())
print(json.dumps({'tensors':len(mods),'elements':tot,'bit_mismatches':mis,'mismatched_tensors':bad,'aggregate_update_lost_rel_l2':(num**0.5)/(den**0.5)}))
