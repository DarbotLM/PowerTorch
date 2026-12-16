# PowerTorch

PowerTorch is a PowerShell-native tensor, autograd, DirectML, ONNX, and
checkpoint runtime for Darbot. It is being built as a no-Python replacement
path for the PyTorch workloads used by Darbot; the current repository contains
the verified foundation, not full PyTorch parity.

[Website](https://darbotlm.github.io/PowerTorch/) ·
[Compatibility matrix](https://darbotlm.github.io/PowerTorch/#compatibility) ·
[Architecture](docs/architecture.md) ·
[Security model](docs/security.md)

## ONNX automation

PowerTorch hosts PowerShell workflows for both DarbotLM ONNX projects.
Use [FONNX](https://github.com/DarbotLM/fonnx) for native F# execution and
device selection. Use [PONNX](https://github.com/DarbotLM/ponnx) for Python
ONNX development and CPython wheels. Keep PowerShell orchestration here so
the two runtimes can be tested and used independently.

## What works now

- .NET 11 managed tensor/storage and shape/stride contracts.
- CPU float/bfloat16 tensor arithmetic plus reshape, permute/transpose, slice,
  batched matmul, softmax, layer/RMS norm, embedding, grouped/causal Conv1D,
  transposed Conv1D, rotary embeddings, causal grouped-query attention,
  concatenation/KV-cache append, arg-max, normal initialization, GELU, and
  sin/cos.
- Reverse-mode autograd and one-step AdamW for float32/float64.
- Native C++/DirectML device creation, synchronization, and float32
  element-wise add over a D3D12/DirectML compiled operator.
- Safe safetensors metadata parsing and bounded real tensor reads, including
  BF16 and indexed sharded checkpoint placement into bounded CPU tensors.
- ONNX Runtime CPU graph execution with bounded input/output RAM and owned
  `Tensor` results. Native ONNX operations run in an isolated .NET 11 CLI
  process so a native provider fault cannot terminate the PowerShell host.
- Binary PowerShell module with device, tensor, checkpoint, ONNX, backward,
  optimizer, and health cmdlets.
- Explicit managed-host residency and safe CPU host-copy transfer; accelerator
  transfers remain unavailable until device-owned tensors exist.
- Real-checkpoint verification against the existing Florence safetensors file.

## Verified snapshot

The latest local verification records:

- Release/Debug build: 0 warnings, 0 errors.
- 12 synthetic xUnit checks and 3 synthetic Pester CPU operation checks passed
  in the current environment.
- DirectML health verified on NVIDIA T1000 8GB.
- Native DirectML add matched CPU on real Florence tensor data.
- Florence safetensors: 665 tensors, 926,065,664 data bytes.

Model-dependent tests intentionally use real approved local assets and are not
run in public CI.

## Build

Requirements:

- Windows 11 x64
- PowerShell 7.7+
- .NET 11 SDK
- Visual Studio 2022 C++ build tools
- CMake 3.20+

The public libraries multi-target .NET 10 and .NET 11. The PowerShell binary
module and `PowerTorch.Cli` target .NET 11 to match PowerShell 7.7.

```powershell
pwsh -NoProfile -File .\scripts\Build-PowerTorch.ps1 -Configuration Release
pwsh -NoProfile -File .\scripts\Test-PowerTorch.ps1 -Configuration Release
```

From Windows, run `.\install.cmd` to build Release and install the PowerTorch
module into the current user's PowerShell module path. The root launcher
delegates to `scripts\Install-PowerTorch.ps1`; pass `-ManagedOnly` when DirectML
native tooling is unavailable, or `-InstallRoot <path>` for another module
repository.

## Native vision library

`src\PowerTorch.Vision` provides native RapidOCR and segmented Florence ONNX
inference for .NET 10/11, using PowerTorch-owned tensors and ONNX Runtime CPU.
Clipper2 expands OCR text polygons; OpenCvSharp handles images and crops;
Microsoft.ML.Tokenizers handles Florence text. No Python runtime is required.

```powershell
dotnet build .\src\PowerTorch.Vision\PowerTorch.Vision.csproj -c Release -f net11.0
```

The project is included in `PowerTorch.slnx`. Model weights remain external:
`assets\models\model-manifest.json` pins their URLs, lengths, and SHA-256 hashes.
The sibling WinLM checkout's `scripts\Install-NativeVisionModels.ps1 -OcrOnly`
installs the three native OCR models without Python or caption-model conversion.
Generic Florence ONNX weights are not a substitute for the tuned OmniParser
checkpoint; full icon captioning requires its separately verified graph export.

## Use the binary PowerShell module

```powershell
Import-Module .\artifacts\module\PowerTorch.psd1

Get-PowerTorchInfo
Get-PowerTorchDevice -Backend DirectML
Test-PowerTorch -DirectML
Get-PowerTorchCheckpoint -Path .\path\to\model.safetensors
Get-PowerTorchOnnx -Path .\path\to\model.onnx
```

Read a real checkpoint tensor, execute a native operation, and inspect the
result:

```powershell
$tensor = Read-PowerTorchCheckpointTensor `
    -Path .\weights\model.safetensors `
    -MaximumBytes 100000

$result = Invoke-PowerTorchOperation `
    -Operation Add `
    -Left $tensor `
    -Right $tensor `
    -Backend DirectML

Get-PowerTorchTensor -Tensor $result
```

Load a safetensors entry directly into managed CPU storage:

```powershell
$weight = Read-PowerTorchCheckpointTensor `
    -Path .\weights\model.safetensors `
    -TensorName encoder.layer_norm.weight `
    -MaximumBytes 100000000
```

Execute a converted ONNX graph on CPU. Inputs and outputs remain PowerTorch
`Tensor` objects; the default aggregate limit is 1 GB for each direction:

```powershell
$image = New-PowerTorchTensor -Float32 $pixels -Shape 1, 3, 640, 640
$outputs = Invoke-PowerTorchOnnx `
    -Path .\weights\detector.onnx `
    -Input @{ images = $image } `
    -MaximumInputBytes 100000000 `
    -MaximumOutputBytes 100000000
$outputs['output']
```

## Runtime boundary

PowerTorch does not link to Python, start Python, or require a Python virtual
environment. ONNX Runtime CPU and DirectML operations are hosted through a
native .NET CLI process because in-process ONNX initialization can terminate
the PowerShell host on some Windows runtime combinations. CPU
tensor/autograd/optimizer operations remain in-process.

Device transfer and tensor residency are intentionally not exposed yet:
`Tensor` currently owns bounded managed CPU bytes, while the DirectML bridge
accepts host copies and has no persistent device tensor object, ownership model,
or safe transfer lifecycle. A partial transfer command would therefore claim
residency that the runtime cannot guarantee.

PyTorch may be used only as an isolated development parity oracle. It is not a
PowerTorch runtime dependency. `Invoke-PowerTorchOnnx` and
`Get-PowerTorchOnnx` are CPU/DirectML CLI-backed. CPU execution is the stable
PowerShell path; DirectML ONNX metadata inspection uses the same isolated
process boundary.

## Public status and scope

PowerTorch targets broad compatibility over time, but currently reports gaps
explicitly:

- model construction for YOLO/Florence/causal-LM layers
- broadcasting, general strided views, indexing, higher-order autograd, AMP
- distributed collectives and sharded checkpoints
- DirectML tensor residency/graph compiler parity beyond initial operators
- TorchScript/`.pt` safe archive reconstruction
- end-to-end VibeVoice, OmniParser, and Unsloth migration

See [compatibility-gaps.md](docs/compatibility-gaps.md) for the source-derived
roadmap and [compatibility.json](docs/compatibility.json) for the machine-readable
matrix.

For screenshot, image, video, recording, and Yumlog/dlm_apim integration, see
[omniparser-media-semantics.md](docs/omniparser-media-semantics.md).

## Repository layout

```text
src/
  PowerTorch.Abstractions/       dtypes, devices, tensor descriptors
  PowerTorch.Core/               tensor storage and dispatcher
  PowerTorch.Cpu/                CPU kernels
  PowerTorch.DirectML/           managed DirectML facade
  PowerTorch.DirectML.Native/    C++/DirectML C ABI
  PowerTorch.Serialization/      safetensors and ONNX interop
  PowerTorch.Autograd/           reverse-mode graph
  PowerTorch.Optim/              AdamW
  PowerTorch.PowerShell/         binary PowerShell cmdlets
  PowerTorch.Cli/                isolated native ONNX host
scripts/                         build/test/pages automation
tests/                           xUnit and Pester tests
docs/                            architecture, ABI, security, compatibility
site/                            GitHub Pages source
```

## License

MIT. See [LICENSE](LICENSE).
