# Build a smaller Qwen4 checkpoint from an NVFP4 one: attention + output matrix to MXFP8 (E4M3 values, one power-of-two scale per 32
# values). Saves about 2 GiB of VRAM. Experts, n-gram table, tokenizer etc. are hard-linked, so src and dst must be on one filesystem.
# CPU only. Never writes into an existing file. Run it with venv-qwen4/bin/python.
# usage: build_mx8.py <src dir> <dst dir> [--replace tensors.safetensors] [--no-quant]
import json,os,re,sys,torch
from safetensors import safe_open
from safetensors.torch import save_file
quant='--no-quant' not in sys.argv
ATT=re.compile(r'^model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))\.weight$')
isq=lambda k: quant and (k=='lm_head.weight' or bool(ATT.match(k)))
def mx8(w):
    x=w.float().view(w.shape[0],-1,32); a=x.abs().amax(-1)
    e=torch.ceil(torch.log2(torch.clamp(a,min=2.0**-120)/448.0)).clamp(-127,127)      # 448 = largest E4M3 value
    e=torch.where(a/torch.exp2(e)>448,e+1,e); e=torch.where(a==0,torch.zeros_like(e),e)
    v=(x/torch.exp2(e)[...,None]).to(torch.float8_e4m3fn)
    err=((v.float()*torch.exp2(e)[...,None]-x).norm()/x.norm()).item()
    return v.view(w.shape).contiguous(),(e+127).to(torch.uint8).contiguous(),err
if __name__=='__main__':
    src,dst=sys.argv[1:3]; rep=sys.argv[sys.argv.index('--replace')+1] if '--replace' in sys.argv else None
    os.makedirs(dst); R=safe_open(rep,'pt') if rep else None; rk=set(R.keys()) if R else set(); used=set()
    idx=json.load(open(f'{src}/model.safetensors.index.json')); wm=dict(idx['weight_map']); errs=[]; n=0
    touched=sorted({f for k,f in wm.items() if isq(k) or k in rk})
    for f in sorted(os.listdir(src)):
        s=f'{src}/{f}'
        if f in touched or f in ('config.json','model.safetensors.index.json','hyperqwen.env','README.md'): continue
        if f.startswith('.'): continue      # .cache of `hf download --local-dir`, .gitattributes
        if os.path.isdir(s):
            os.makedirs(f'{dst}/{f}')
            for g in os.listdir(s): os.link(os.path.realpath(f'{s}/{g}'),f'{dst}/{f}/{g}')
        else: os.link(os.path.realpath(s),f'{dst}/{f}')
    for f in touched:
        out={}
        with safe_open(f'{src}/{f}','pt') as h:
            for k in h.keys():
                t=h.get_tensor(k)
                if k in rk:
                    r=R.get_tensor(k); assert r.shape==t.shape and r.dtype==t.dtype,k; t=r; used.add(k)
                if isq(k):
                    assert t.dtype==torch.bfloat16 and t.shape[1]%32==0,k
                    v,sc,e=mx8(t); out[k]=v; out[k+'_scale']=sc; wm[k+'_scale']=f; errs.append((e,k)); n+=1
                else: out[k]=t.clone()
        save_file(out,f'{dst}/{f}',metadata={'format':'pt'}); print('wrote',f,len(out),'tensors',round(os.path.getsize(f'{dst}/{f}')/2**30,2),'GiB',flush=True)
    assert used==rk,(len(used),len(rk))
    idx['weight_map']=wm; idx['metadata']={**idx.get('metadata',{}),'total_size':sum(os.path.getsize(f'{dst}/{f}') for f in os.listdir(dst) if f.endswith('.safetensors'))}
    json.dump(idx,open(f'{dst}/model.safetensors.index.json','w'))
    c=json.load(open(f'{src}/config.json'))
    if quant:
        q=c['quantization_config']; q['format']='mixed-precision'
        w=dict(num_bits=8,type='float',strategy='group',group_size=32,symmetric=True,dynamic=False,scale_dtype='torch.uint8',zp_dtype='torch.uint8')
        q['config_groups']['group_1']=dict(targets=[r're:.*\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$',r're:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$',r're:.*lm_head$'],
            weights=w,input_activations={**w,'dynamic':True},output_activations=None,format='mxfp8-quantized')
        q['ignore']=[i for i in q['ignore'] if i not in ('lm_head',r're:.*lm_head$',r're:.*\.self_attn\..*',r're:.*\.linear_attn\..*')]
    json.dump(c,open(f'{dst}/config.json','w'),indent=2)
    print(f'{n} matrices to 8 bit, {len(used)} replaced'); errs.sort(); 
    if errs: print('relative error: median %.4f, worst %.4f (%s)'%(errs[len(errs)//2][0],*errs[-1]))
