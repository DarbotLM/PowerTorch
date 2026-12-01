# PowerTorch architecture

PowerTorch separates stable public contracts from execution backends.

## Layers

1. `PowerTorch.Abstractions`: dtypes, devices, tensor descriptors, ABI
   contracts, backend capability reports.
2. `PowerTorch.Core`: tensor/storage handles, shape/stride validation,
   dispatcher, execution context.
3. `PowerTorch.Cpu`: correctness-first CPU kernels.
4. `PowerTorch.DirectML`: DirectML device and graph execution facade.
5. `PowerTorch.Cuda`: independent native CUDA backend.
6. `PowerTorch.Autograd`, `PowerTorch.Nn`, `PowerTorch.Optim`: eager
   differentiation, modules, and training.
7. `PowerTorch.Serialization`: safetensors, ONNX, and safe TorchScript/archive
   readers.
8. `PowerTorch.Compiler`: typed graph IR, shape inference, fusion, lowering.
9. `PowerTorch.Distributed`: collectives, rank/device mapping, checkpoint
   sharding and recovery.
10. `PowerTorch.PowerShell`: binary cmdlets over the same managed APIs.

ONNX Runtime CPU inference runs through `OnnxModel.Run`. Inputs are contiguous
host-resident `Tensor` values and outputs are copied into independently owned
host tensors. Aggregate input and output byte budgets are checked before the
corresponding ONNX copy. Cancellation terminates the active ONNX run.

ONNX Runtime CPU and DirectML initialization is isolated in `PowerTorch.Cli`.
The public libraries and direct .NET 11 consumers call `OnnxModel.Run`; the
PowerShell bridge marshals tensors to the .NET 11 child process over structured
JSON and base64 bytes. This keeps a native provider failure outside the
PowerShell host. `Invoke-PowerTorchOnnx` deliberately selects CPU. Python is not
involved.

## Backend selection

Backend choice is explicit. No operator silently changes device, dtype, or
precision. The CPU backend is the correctness fallback. DirectML is the first
accelerated backend because it runs on the broad Windows DirectX 12 adapter
surface. CUDA is a separate backend with the same dispatcher contract.

## Runtime boundary

PowerShell imports a binary module. Managed code owns public objects and safe
handles. C++ native libraries own D3D12/DirectML/CUDA resources behind opaque
ABI handles. Python and PyTorch are not linked, loaded, or spawned.

## Compatibility model

The shipped `compatibility.json` reports every supported operation and
checkpoint form as `supported`, `partial`, or `unsupported`. A partial entry
must name its restrictions. An unsupported entry throws a categorized error.

## Initial vertical slices

1. Safe bounded tensor loading from Florence safetensors directly into managed
   CPU storage.
2. DirectML device enumeration and synchronized upload/readback.
3. CPU and DirectML tensor execution for the OmniParser post-processing
   operator subset.
4. Converted ONNX graph execution with bounded CPU RAM; YOLO/Florence model
   preprocessing and post-processing still need their own native adapters.
5. Florence generation, then LoRA + AdamW for one retained BitNet training
   step.
