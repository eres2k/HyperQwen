# DFlash2 draft to 8 bit: the linear layers vLLM can quantize; convolutions, selector and norms stay 16 bit.
# usage: build_draft_mx8.py <src dir> <dst dir>   (same filesystem, CPU only, run it with venv-qwen4/bin/python)
import json,os,re,sys,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from build_mx8 import mx8
from safetensors import safe_open
from safetensors.torch import save_file
src,dst=sys.argv[1:3]; os.makedirs(dst)
Q=re.compile(r'(^fc|\.self_attn\.(q|k|v|o)_proj|\.mlp\.(gate|up|down)_proj)\.weight$'); out={}; n=0
fs=[f for f in os.listdir(src) if f.endswith('.safetensors')]; assert len(fs)==1,fs
with safe_open(f'{src}/{fs[0]}','pt') as h:
    for k in h.keys():
        t=h.get_tensor(k)
        if Q.search(k): v,s,e=mx8(t); out[k]=v; out[k+'_scale']=s; n+=1
        else: out[k]=t.clone()
save_file(out,f'{dst}/{fs[0]}',metadata={'format':'pt'})
for f in os.listdir(src):
    if f not in fs+['config.json'] and not f.startswith('.') and os.path.isfile(f'{src}/{f}'): os.link(os.path.realpath(f'{src}/{f}'),f'{dst}/{f}')
c=json.load(open(f'{src}/config.json'))
w=dict(num_bits=8,type='float',strategy='group',group_size=32,symmetric=True,dynamic=False,scale_dtype='torch.uint8',zp_dtype='torch.uint8')
c['quantization_config']=dict(quant_method='compressed-tensors',format='mxfp8-quantized',quantization_status='compressed',kv_cache_scheme=None,
  config_groups=dict(group_0=dict(targets=['Linear'],weights=w,input_activations={**w,'dynamic':True},output_activations=None,format='mxfp8-quantized')),
  ignore=['lm_head','re:.*kernel_projection$','re:.*candidate_selector.*','re:.*hidden_projection$'])
json.dump(c,open(f'{dst}/config.json','w'),indent=2); print(n,'matrices to 8 bit,',round(os.path.getsize(f'{dst}/{fs[0]}')/2**20),'MiB')
