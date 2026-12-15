import time, torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache

# random weights, speed is the same as the real checkpoint
cfg = AutoConfig.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
cfg.initializer_range = 0.02
for dt in [torch.float32, torch.bfloat16]:
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).to("cuda", dt).eval()
    for b in [1, 2, 4, 8, 16, 32]:
        with torch.no_grad():
            c = DynamicCache()
            out = m(torch.randint(0, 17000, (b, 800), device="cuda"), past_key_values=c, use_cache=True, return_dict=True)
            x = torch.randint(0, 17000, (b, 1), device="cuda")
            for i in range(250):
                if i == 50:
                    torch.cuda.synchronize(); t = time.time()
                out = m(x, past_key_values=c, use_cache=True, return_dict=True)
                x = out.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
        print(dt, "batch", b, round(200 / (time.time() - t), 1), "steps/s", flush=True)
    del m
