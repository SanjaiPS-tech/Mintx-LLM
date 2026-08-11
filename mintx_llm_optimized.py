"""
mintx LLM - Optimized Mobile Version with Quantization
========================================================
Applies dynamic quantization for smaller size and faster mobile inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# CONFIG (must match training)
# ============================================================
BLOCK_SIZE = 32
N_EMBD = 64
N_HEAD = 4
N_LAYER = 1
DROPOUT = 0.1

VOCAB_SIZE = None
stoi = None
itos = None
encode = None
decode = None

# ============================================================
# MODEL ARCHITECTURE
# ============================================================
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = N_EMBD // N_HEAD
        self.heads = nn.ModuleList([Head(head_size) for _ in range(N_HEAD)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.ReLU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention()
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class MintxLLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ============================================================
# LOAD CHECKPOINT
# ============================================================
def load_mintx(checkpoint_path, device='cpu'):
    global VOCAB_SIZE, stoi, itos, encode, decode
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    VOCAB_SIZE = checkpoint['VOCAB_SIZE']
    stoi = checkpoint['stoi']
    itos = checkpoint['itos']
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: ''.join(itos[i] for i in l)
    
    model = MintxLLM(VOCAB_SIZE).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


# ============================================================
# QUANTIZATION (Dynamic Quantization for Mobile)
# ============================================================
def quantize_model(model):
    """Apply dynamic quantization to Linear layers only (embeddings stay FP32)"""
    quantized = torch.quantization.quantize_dynamic(
        model, 
        {nn.Linear},  # Quantize only Linear layers
        dtype=torch.qint8
    )
    return quantized


def quantize_model_static(model, calibration_data=None):
    """Static quantization for maximum compression (requires calibration)"""
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)
    
    if calibration_data is not None:
        with torch.no_grad():
            for data in calibration_data:
                model(data)
    
    torch.quantization.convert(model, inplace=True)
    return model


# ============================================================
# EXPORT TO ONNX (for ONNX Runtime Mobile)
# ============================================================
def export_onnx(model, output_path, device='cpu'):
    model.eval()
    dummy_input = torch.randint(0, VOCAB_SIZE, (1, BLOCK_SIZE), dtype=torch.long, device=device)
    
    # Wrapper for inference-only export
    class InferenceWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, idx):
            logits, _ = self.model(idx)
            return logits
    
    wrapper = InferenceWrapper(model)
    
    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        input_names=['input_ids'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'sequence'},
            'logits': {0: 'batch', 1: 'sequence'}
        },
        opset_version=14,
        do_constant_folding=True
    )
    print(f"Exported ONNX model to: {output_path}")


# ============================================================
# EXPORT TO TORCHSCRIPT (for PyTorch Mobile)
# ============================================================
def export_torchscript(model, output_path, device='cpu'):
    model.eval()
    dummy_input = torch.randint(0, VOCAB_SIZE, (1, BLOCK_SIZE), dtype=torch.long, device=device)
    
    class InferenceWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, idx):
            logits, _ = model(idx)
            return logits
    
    wrapper = InferenceWrapper(model)
    scripted = torch.jit.trace(wrapper, dummy_input)
    scripted.save(output_path)
    print(f"Exported TorchScript model to: {output_path}")


# ============================================================
# OPTIMIZE FOR MOBILE (Main Entry Point)
# ============================================================
def optimize_for_mobile(checkpoint_path, output_dir='.', device='cpu'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading mintx LLM from {checkpoint_path} on {device}...")
    model = load_mintx(checkpoint_path, device)
    print(f"Vocab size: {VOCAB_SIZE}, Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # 1. Export original TorchScript
    print("\n1. Exporting original TorchScript...")
    export_torchscript(model, os.path.join(output_dir, 'mintx.pt'), device)
    
    # 2. Export ONNX
    print("\n2. Exporting ONNX...")
    export_onnx(model, os.path.join(output_dir, 'mintx.onnx'), device)
    
    # 3. Apply dynamic quantization
    print("\n3. Applying dynamic quantization (int8)...")
    quantized_model = quantize_model(model)
    quantized_path = os.path.join(output_dir, 'mintx_quantized.pt')
    export_torchscript(quantized_model, quantized_path, device)
    
    # 4. Size comparison
    print("\n=== Model Size Comparison ===")
    original_size = os.path.getsize(os.path.join(output_dir, 'mintx.pt')) / 1024
    quantized_size = os.path.getsize(quantized_path) / 1024
    onnx_size = os.path.getsize(os.path.join(output_dir, 'mintx.onnx')) / 1024
    
    print(f"Original TorchScript:  {original_size:.1f} KB")
    print(f"Quantized TorchScript: {quantized_size:.1f} KB ({(1-quantized_size/original_size)*100:.1f}% reduction)")
    print(f"ONNX:                  {onnx_size:.1f} KB")
    
    # 5. Verify quantized model works
    print("\n4. Verifying quantized model...")
    test_prompt = "First Citizen:"
    context = torch.tensor([encode(test_prompt)], dtype=torch.long, device=device)
    
    with torch.no_grad():
        original_out = model.generate(context.clone(), max_new_tokens=50, temperature=0.8, top_k=40)
        quantized_out = quantized_model.generate(context.clone(), max_new_tokens=50, temperature=0.8, top_k=40)
    
    print(f"Original:  {decode(original_out[0].tolist())[len(test_prompt):]}")
    print(f"Quantized: {decode(quantized_out[0].tolist())[len(test_prompt):]}")
    
    # 6. Save vocab separately for mobile integration
    import json
    vocab_path = os.path.join(output_dir, 'mintx_vocab.json')
    with open(vocab_path, 'w') as f:
        json.dump({'stoi': stoi, 'itos': {str(k): v for k, v in itos.items()}}, f)
    print(f"\nSaved vocab to: {vocab_path}")
    
    print("\n✅ Mobile optimization complete!")
    print(f"   Use mintx_quantized.pt for PyTorch Mobile (smallest)")
    print(f"   Use mintx.onnx for ONNX Runtime Mobile (cross-platform)")
    print(f"   Use mintx_vocab.json for tokenizer in mobile app")


# ============================================================
# CLI
# ============================================================
if __name__ == '__main__':
    import sys
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description='mintx LLM - Tiny GPT for Mobile (Optimized)')
    parser.add_argument('checkpoint', nargs='?', default='mintx_model.pt', help='Path to model checkpoint')
    parser.add_argument('--output-dir', type=str, default='.', help='Output directory for exports')
    parser.add_argument('--export-onnx', metavar='PATH', help='Export to ONNX format')
    parser.add_argument('--export-torchscript', metavar='PATH', help='Export to TorchScript format')
    parser.add_argument('--quantize', action='store_true', help='Apply dynamic quantization')
    parser.add_argument('--optimize-all', action='store_true', help='Run full mobile optimization pipeline')
    parser.add_argument('--prompt', type=str, help='Generate from prompt and exit')
    parser.add_argument('--max-tokens', type=int, default=200, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=40, help='Top-k sampling')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'], help='Device')
    
    args = parser.parse_args()
    
    device = 'cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device)
    
    if args.optimize_all:
        optimize_for_mobile(args.checkpoint, args.output_dir, device)
        sys.exit(0)
    
    print(f"Loading mintx LLM from {args.checkpoint} on {device}...")
    model = load_mintx(args.checkpoint, device)
    print(f"Vocab size: {VOCAB_SIZE}, Params: {sum(p.numel() for p in model.parameters()):,}")
    
    if args.quantize:
        print("Applying dynamic quantization...")
        model = quantize_model(model)
    
    if args.export_onnx:
        export_onnx(model, args.export_onnx, device)
    
    if args.export_torchscript:
        export_torchscript(model, args.export_torchscript, device)
    
    if args.prompt:
        context = torch.tensor([encode(args.prompt)], dtype=torch.long, device=device)
        out = model.generate(context, max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k)
        generated = decode(out[0].tolist())[len(args.prompt):]
        print(f"\n>>> {args.prompt}")
        print(f"<<< {generated}")
        sys.exit(0)
    
    # Default: interactive demo
    print("\n=== mintx LLM Demo ===")
    print("Enter a prompt (or 'quit' to exit):")
    
    try:
        while True:
            prompt = input("\n>>> ")
            if prompt.lower() in ('quit', 'exit', 'q'):
                break
            
            context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(context, max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k)
            generated = decode(out[0].tolist())[len(prompt):]
            print(f"<<< {generated}")
    except EOFError:
        pass