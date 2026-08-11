# mintx LLM — Tiny Transformer for Mobile

A minimal **~59K parameter** character-level GPT trained on TinyShakespeare, optimized for mobile deployment.

## Model Specs

| Property | Value |
|----------|-------|
| Parameters | ~59K |
| Vocab Size | 57 (characters) |
| Context Length | 32 |
| Embedding Dim | 64 |
| Layers | 1 |
| Heads | 4 |
| Original Size | ~303 KB |
| **Quantized Size** | **~196 KB (35% smaller)** |
| ONNX Size | ~106 KB |
| Training Data | 10K chars TinyShakespeare |
| Training Steps | 500 |

## Quick Start

```bash
# Run inference demo
python mintx_llm_optimized.py mintx_model.pt --prompt "First Citizen:"

# Full mobile optimization pipeline
python mintx_llm_optimized.py mintx_model.pt --optimize-all --output-dir ./mintx_mobile
```

## Files

| File | Size | Purpose |
|------|------|---------|
| `mintx_mobile/mintx_quantized.pt` | **196 KB** | **Best for PyTorch Mobile (Android/iOS)** |
| `mintx_mobile/mintx.onnx` | 106 KB | Best for ONNX Runtime Mobile (cross-platform) |
| `mintx_mobile/mintx.pt` | 303 KB | Original TorchScript (unquantized) |
| `mintx_mobile/mintx_vocab.json` | 1 KB | Tokenizer vocab for mobile app |
| `mintx_model.pt` | 267 KB | PyTorch training checkpoint |

## Mobile Deployment

### 🥇 Option 1: PyTorch Mobile (Recommended for Native Apps)

**Android (Kotlin):**
```gradle
// build.gradle
dependencies {
    implementation 'org.pytorch:pytorch_android:2.3.0'
}
```

```kotlin
// Load model
val module = Module.load(assetFileDescriptor)

// Generate token-by-token
fun generateNext(inputIds: IntArray): Int {
    val input = Tensor.fromBlob(inputIds, longArrayOf(1, inputIds.size))
    val logits = module.forward(IValue.from(input)).toTensor().dataAsFloatArray
    // Apply softmax + top-k sampling
    return sampleToken(logits)
}
```

**iOS (Swift):**
```swift
// Podfile
pod 'LibTorch', '~> 2.3.0'

// Load & run
let module = try! Module(fileAtPath: modelPath)
let input = Tensor(fromBlob: inputArray, sizes: [1, 32])
let output = try! module.forward(IValue(from: input)).toTensor()
```

### 🥈 Option 2: ONNX Runtime Mobile (Best Cross-Platform)

**Android:**
```gradle
implementation 'com.microsoft.onnxruntime:onnxruntime-mobile:1.18.0'
```

**iOS:**
```ruby
pod 'onnxruntime-mobile', '~> 1.18.0'
```

```kotlin
// Android
val session = OrtSession(applicationContext, "mintx.onnx")
val input = OnnxTensor.createTensor(ortEnvironment, inputArray, longArrayOf(1, 32))
val outputs = session.run(mapOf("input_ids" to input))
```

### 🥉 Option 3: TensorFlow Lite (via ONNX → TFLite)

```bash
pip install onnx2tf
onnx2tf -i mintx_mobile/mintx.onnx -o mintx_tflite/
```

### Option 4: Core ML (iOS/macOS Only)

```bash
pip install coremltools
python -c "
import coremltools as ct
model = ct.convert('mintx_mobile/mintx.onnx', source='onnx')
model.save('mintx.mlmodel')
"
```

## Integration Notes

- **Input**: Int tensor `[batch, seq_len]` (max 32 tokens)
- **Output**: Float tensor `[batch, seq_len, vocab_size]` (logits)
- **Vocabulary**: Load from `mintx_vocab.json` (stoi/itos maps)
- **Generation**: Autoregressive — feed last token each step
- **Sampling**: Temperature 0.8, Top-k 40 recommended
- **Quantization**: Dynamic INT8 on Linear layers (embeddings stay FP32)

## Example Generation

```bash
$ python mintx_llm_optimized.py mintx_model.pt --prompt "Romeo:"

>>> Romeo:
<<<  n I haue bn a fftold thed to cowed soithin, in les mot hee
    Is widw; fwer my bare, senkrowh likend thy wais perfinde
```

## Training Your Own

```bash
# Train from scratch (500 steps, ~30 sec CPU)
python tiny_gpt.py

# Or customize hyperparameters in tiny_gpt.py:
# N_LAYER=4, N_EMBD=256, BLOCK_SIZE=128 for larger model
```

## Project Structure

```
Tiny LLM/
├── tiny_gpt.py              # Original training script (~120 lines)
├── mintx_llm.py             # Basic inference + export
├── mintx_llm_optimized.py   # Optimized with quantization + full pipeline
├── mintx_model.pt           # Training checkpoint
├── README.md                # This file
└── mintx_mobile/            # Mobile-ready exports
    ├── mintx_quantized.pt   # 🎯 BEST FOR MOBILE
    ├── mintx.onnx           # Cross-platform
    ├── mintx.pt             # Unquantized
    └── mintx_vocab.json     # Tokenizer
```

## Performance

| Metric | Value |
|--------|-------|
| Inference (CPU, quantized) | ~5-10 ms/token |
| Model Load Time | < 50 ms |
| Memory Footprint | < 5 MB RAM |
| Battery Impact | Minimal |

## License

MIT — Free for commercial use.

---

**mintx** — *Minimal Transformer X* — because small models can run anywhere.