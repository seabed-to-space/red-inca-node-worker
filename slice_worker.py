import os # To access Linux OS environment variables.
import gc # For RAM deallocation.
import torch
import numpy as np
# As servers language is HTTP, `FastAPI` must be imported.
from fastapi import FastAPI, Request, Response, HTTPException
from transformers import AutoModelForCausalLM, AutoConfig

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
START_LAYER = int(os.getenv("START_LAYER", "0"))
END_LAYER = int(os.getenv("END_LAYER", "14"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# `float16` because we are using NVIDIA T4/RTX Tensor Cores.
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

app = FastAPI(title=f"Red Inca Tensor Slice Worker [{START_LAYER}:{END_LAYER}]")

config = AutoConfig.from_pretrained(MODEL_ID)
#full_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE) #It was loaded to RAM before slicing, and it was giving runtime error as port 8000 was already killed by excessive RAM usage.
full_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=DTYPE, low_cpu_mem_usage=True
)

# Extract ONLY assigned intermediate layers (Zero-Knowledge isolation)
sliced_layers = torch.nn.ModuleList(full_model.model.layers[START_LAYER:END_LAYER]).to(DEVICE).eval()
rotary_emb = full_model.model.rotary_emb.to(DEVICE).eval() #`eval` to switch from training to inference mode.
hidden_size = config.hidden_size

# Purge embeddings, unused layers, and LM head from VRAM/RAM
del full_model
gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()

@app.get("/health")
def health():
    return {"status": "ONLINE", "layers": f"{START_LAYER}:{END_LAYER}"}

@app.post("/forward_slice")
async def forward_slice(request: Request):
    raw_bytes = await request.body()
    seq_len = int(request.headers.get("X-Seq-Len", "0"))
    if seq_len <= 0:
        raise HTTPException(status_code=400, detail="Missing X-Seq-Len header.")

    np_dtype = np.float16 if DTYPE == torch.float16 else np.float32
    arr = np.frombuffer(raw_bytes, dtype=np_dtype).reshape(1, seq_len, hidden_size)
    hidden_states = torch.from_numpy(arr.copy()).to(DEVICE)

    position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    cos, sin = rotary_emb(hidden_states, position_ids)

    with torch.inference_mode():
        for layer in sliced_layers:
            layer_out = layer(
                hidden_states,
                position_ids=position_ids,
                position_embeddings=(cos, sin),
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

    out_bytes = hidden_states.cpu().numpy().astype(np_dtype).tobytes()
    return Response(
        content=out_bytes,
        media_type="application/octet-stream",
        headers={"X-Seq-Len": str(seq_len)}
  )
