# Red Inca Node Worker (`red-inca-node-worker`)
**Open-Source Edge Tensor-Slice Runtime for the Red Inca de IA Distributed Inference Network**

Part of the **[Seabed-to-Space Infrastructure Loop (`@seabed-to-space`)](https://github.com)** — uniting marine wave baseload power (**BlueWave Peru**), propellantless orbital launch (**Stratonex**), and sovereign distributed AI compute (**Red Inca de IA**).

---

### Architectural Overview: Zero-Knowledge Activation Slicing
`slice_worker.py` is the open-source compute runtime deployed on verified consumer and institutional GPU nodes across Peru (starting with the **Piura Pilot Cluster**). 

To comply with Peruvian Personal Data Protection Law (**Ley N.° 29733**) and enterprise data-residency requirements (**SBS / MINSA**), worker nodes operate under strict **Layer 02 Zero-Knowledge Isolation**:

1. **No Tokenizer or Vocabulary Access:** `slice_worker.py` loads **only** an assigned contiguous slice of intermediate neural network layers (`model.layers[START_LAYER:END_LAYER]`) and immediately purges input embedding tables (`embed_tokens`) and output language-model heads (`lm_head`) from RAM and VRAM.
2. **Raw Binary Tensor Transport:** Workers never receive UTF-8 prompt strings or integer token IDs. All network payloads arrive and depart as raw `float16` / `float32` activation buffers (`application/octet-stream`).
3. **Deterministic Consensus Compatibility:** All worker slices execute strictly in `.eval()` and `torch.inference_mode()` with dropout disabled, enabling **Layer 03 Mathematical Tensor Consensus** across unlinked replica nodes.

```text
[ Sovereign Gateway (Private Perimeter) ]
   │  1. Tokenizes & embeds prompt locally (plaintext never leaves)
   ▼  2. Dispatches raw float16 activation tensor (bytes)
[ Worker Node A: slice_worker.py (Layers 0..k) ]  <── Parallel Shadow Replica (Consensus Check)
   │  3. Computes intermediate hidden states
   ▼  4. Forwards activation tensor (bytes)
[ Worker Node B: slice_worker.py (Layers k+1..N) ]
   │  5. Returns final hidden state (bytes)
   ▼  6. Gateway projects logits & decodes text locally
```

---

### Quickstart: Local Verification & Node Deployment

#### 1. Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

#### 2. Launch a Layer Slice Worker
Configure the assigned layer range (`START_LAYER` to `END_LAYER`) via environment variables and start the ASGI server:

```bash
START_LAYER=0 END_LAYER=14 uvicorn slice_worker:app --host 127.0.0.1 --port 8001
```

#### 3. Verify Node Readiness (`/health`)
```bash
curl http://127.0.0
# Expected output: {"status":"ONLINE","layers":"0:14"}
```

---

### Supported Hardware Tiers (Piura Pilot Configuration)

| Node Tier | Reference Hardware | VRAM | Assigned Workload |
| :--- | :--- | :--- | :--- |
| **Entry** | RTX 4060 / 3060 | 8–12 GB | Lightweight intermediate layer slices / draft verification |
| **Medium** | RTX 4070 / 4070 Ti | 12–16 GB | Mid-depth hybrid SSM-Transformer layer partitions |
| **Advanced** | Dual RTX 4090 | 48 GB | High-throughput parallel pipeline partitions (`144 tok/sec` target)* |

*\*Note: 144 tok/sec reflects projected SSM-hybrid pipeline throughput derived from published NVIDIA Nemotron-H efficiency ratios applied to Red Inca's consumer-GPU baseline.*

---

### License & Governance
* **Worker Runtime (`red-inca-node-worker`):** Released under the **Apache License 2.0** for full operator transparency and enterprise security auditing.
* **Sovereign Orchestration & Distillation Core:** Maintained privately by **Red Inca de IA S.A.C.** (Lima, Peru).
