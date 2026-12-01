# OmniParser media semantics

PowerTorch executes tensors and converted ONNX graphs; it does not invent
semantic meaning. A media pipeline should preserve provider evidence and add
meaning in an application layer before it emits Yumlog or API-M metadata.

## Ownership boundary

| Layer | Owner | Responsibility |
|---|---|---|
| Tensor, checkpoint, CPU ONNX runtime | `PowerTorch` | Safetensors loading, ONNX graph execution, bounded CPU RAM, owned tensor outputs |
| Screen-region parsing | `omniparser3` / `dlm_vision` | YOLO/ONNX region proposals, OCR, Florence captions, labeled image |
| Unified API | `dlm_apim` | `/api/v1/vision/*` proxy, MCP/Activity routes, auth, fleet/node policy |
| Evidence library and media timing | `Yumlog` | Timestamped cards, separate provider layers, provenance, bitdot/MDKG indexing, synthetic aliases |

`dlm_apim` is a gateway, not the inference engine. The preferred no-Python
path is:

```text
client -> dlm_apim:8080 /api/v1/vision/parse
       -> dlm_vision:8008 native worker
       -> PowerTorch CPU ONNX + WinRT OCR
       -> evidence layers -> Yumlog cards / MDKG
```

The existing APIM route can remain stable while its worker changes from Python
and PyTorch to a native .NET process.

## Florence 3.1 role

The converted `florence31_icon_caption` checkpoint provides icon/crop captions.
It should not be treated as a speaker-identity, acoustic-emotion, or
psychological classifier. A native adapter still needs the Florence tokenizer,
image preprocessor, autoregressive generation loop, and model-specific task
tokens. The current local conversion record includes the configuration and
provenance; large `model.safetensors` and `tokenizer.json` assets are external
build inputs.

## Media modes

- **Screenshot and picture:** run once at native dimensions. Emit OCR regions,
  detector boxes, icon captions, and a full-frame local VLM review as separate
  layers.
- **Video:** sample scene changes plus a bounded cadence. Reuse the stable
  region identity only when source hash, crop geometry, and adjacent frame
  evidence agree; otherwise retain timestamp-local evidence.
- **Recording:** combine timestamped frames with transcript, speaker turns, and
  acoustic signal features. Visual aliases never establish voice or person
  identity.
- **Still extracted from video:** retain the parent recording hash, start/end
  interval, frame hash, and extraction parameters.

## Layered attributes

Each semantic attribute is an evidence object:

```json
{
  "name": "perspective",
  "status": "inferred",
  "value": "third-person overview",
  "method": "full-frame local vision review",
  "confidenceKind": "uncalibrated-self-report",
  "evidenceIds": ["region-ocr-17", "frame-review-2"]
}
```

The supported layer names are `visual`, `ocr`, `regions`, `icon_caption`,
`scene_tonality`, `perspective`, `voice`, `audio_tonality`, `confidence`, and
`quality`. Status must be `measured`, `inferred`, or `unknown`; provider scores
must name whether they are calibrated. Unknown is preferred to a plausible but
unsupported value.

## Synthetic persona aliases

Aliases are fictional presentation labels, not inferred identities or clinical
traits. They may summarize observable communication style for retrieval:

- `upbeat_explainer`
- `calm_educator`
- `confident_presenter`
- `soft_philosopher`
- `intelligent_researcher`

For compatibility, tolerate and normalize the legacy spellings
`confident_presentor` and `soft_philosofer`, but emit the corrected canonical
IDs. Every alias assignment must set `source: "synthetic_alias"`,
`calibrated: false`, include evidence IDs, and allow review. The alias must
never replace the speaker's `agentName`, face identity, or transcript.
