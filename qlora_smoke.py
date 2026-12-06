#!/usr/bin/env python3
"""Two-step 4-bit LoRA hardware smoke test; not Umay and not a quality evaluation."""
import argparse, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file

MODEL='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'
TEXTS=['Bu fişte toplam tutar 120 liradır.', 'Belgedeki tarihi ve tutarı kontrol et.']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA is unavailable')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,quantization_config=quant,device_map={'':0})
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model)
    model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable: raise RuntimeError('No trainable adapter parameters')
    before=[p.detach().clone() for p in trainable]
    optimizer=torch.optim.AdamW(trainable,lr=1e-4)
    model.train();losses=[]
    for text in TEXTS:
        inputs=tokenizer(text,return_tensors='pt').to('cuda:0')
        optimizer.zero_grad(set_to_none=True)
        loss=model(**inputs,labels=inputs['input_ids']).loss
        if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite loss')
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    if not any(not torch.equal(a,b) for a,b in zip(before,trainable)): raise RuntimeError('No adapter weight changed')
    model.save_pretrained(args.output,safe_serialization=True)
    saved=load_file(str(args.output/'adapter_model.safetensors'))
    if not saved or not all(torch.isfinite(x).all().item() for x in saved.values()): raise RuntimeError('Saved adapter invalid')
    report={'purpose':'two-step hardware smoke test; not a model quality measurement', 'model':MODEL,'revision':REVISION,'base_license':'Apache-2.0',
            'tokenizer':'base model tokenizer; not Su Iyesi','steps':len(losses),'losses':losses,
            'trainable_parameters':sum(p.numel() for p in trainable),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':round(time.perf_counter()-started,2),
            'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
            'adapter_tensors_checked':len(saved),'adapter_weights_changed':True}
    (args.output/'smoke-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
