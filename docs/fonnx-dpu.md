# FONNX DPU

PowerTorch uses its existing bounded ONNX command for ordinary tensor work.
`scripts\Invoke-FonnxDpu.ps1` exposes FONNX's hardware-aware DPU action path
without copying the provider, queue, schema or receipt implementation.

Set `FONNX_ROOT` to the local FONNX checkout, or place PowerTorch and FONNX
as sibling repositories. Prepare a worker JSON with registered model paths.
The worker file is local configuration and is not included in action traffic.

```powershell
$env:FONNX_ROOT = 'D:\darbotlm\fonnx'
.\scripts\Invoke-FonnxDpu.ps1 `
    -ActionPath D:\darbotlm\fonnx\artifacts\queue\<digest>.action.json `
    -WorkerPath C:\secure-config\fonnx-worker.json
```

For authenticated batch SSH, set `-SshHost dlm-nano1` and
`-RemoteFonnxRoot D:\darbotlm\fonnx`. Paths in the worker file then refer
to the remote host. The returned receipt is schema-validated by the FONNX
controller and includes action, model, runner, binding and provider evidence.

PowerTorch tensor limits remain on `Invoke-PowerTorchOnnx`; FONNX DPU actions
add model SHA-256 checks, admission limits and accelerator evidence. The
wrapper does not reinterpret tensors, convert models or weaken either path.
