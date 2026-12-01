using System.Buffers;
using System.Runtime.InteropServices;
using System.Text.Json;
using Google.Protobuf;
using Onnx;

namespace PowerTorch.Serialization;

public static class Florence31OnnxConverter
{
    public static Florence31OnnxAnalysis Analyze(
        string onnxPath,
        string checkpointPath,
        string? provenancePath = null)
    {
        ModelProto model = LoadModel(onnxPath);
        using var checkpoint = new SafetensorsFile(checkpointPath);
        Dictionary<string, string> legacyNames = ReadLegacyNames(provenancePath);
        Dictionary<string, NodeProto> users = model.Graph.Node
            .SelectMany(node => node.Input
                .Where(input => model.Graph.Initializer
                    .Any(initializer => initializer.Name == input))
                .Select(input => new KeyValuePair<string, NodeProto>(
                    input,
                    node)))
            .GroupBy(pair => pair.Key, StringComparer.Ordinal)
            .ToDictionary(
                group => group.Key,
                group => group.First().Value,
                StringComparer.Ordinal);

        var mapped = new List<Florence31OnnxMapping>();
        var unmatched = new List<Florence31OnnxInitializer>();
        foreach (TensorProto initializer in model.Graph.Initializer)
        {
            users.TryGetValue(initializer.Name, out NodeProto? node);
            if (TryMap(
                initializer,
                node,
                checkpoint,
                legacyNames,
                WeightPrefix(model.Graph),
                out OnnxWeightMapping? mapping))
            {
                mapped.Add(new Florence31OnnxMapping(
                    initializer.Name,
                    mapping!.CheckpointName,
                    initializer.Dims.ToArray(),
                    checkpoint.GetTensor(mapping.CheckpointName).Shape.ToArray(),
                    mapping.Transpose));
            }
            else
            {
                unmatched.Add(new Florence31OnnxInitializer(
                    initializer.Name,
                    initializer.DataType,
                    initializer.Dims.ToArray(),
                    node?.Name ?? string.Empty));
            }
        }
        return new Florence31OnnxAnalysis(
            Path.GetFullPath(onnxPath),
            mapped,
            unmatched);
    }

    public static ValueTask<Florence31OnnxConversionResult> ConvertAsync(
        string onnxPath,
        string checkpointPath,
        string outputPath,
        CancellationToken cancellationToken = default) =>
        ConvertAsync(onnxPath, checkpointPath, outputPath, null, cancellationToken);

    public static async ValueTask<Florence31OnnxConversionResult> ConvertAsync(
        string onnxPath,
        string checkpointPath,
        string outputPath,
        string? provenancePath,
        CancellationToken cancellationToken = default)
    {
        string output = Path.GetFullPath(outputPath);
        if (File.Exists(output))
        {
            throw new IOException($"The ONNX output already exists: {output}");
        }
        Directory.CreateDirectory(
            Path.GetDirectoryName(output) ??
            throw new InvalidOperationException("The ONNX output has no directory."));
        ModelProto model = LoadModel(onnxPath);
        if (model.Graph.Input.Any(input => input.Name == "pixel_values") &&
            model.Graph.Initializer.Any(tensor => tensor.Name == "vision_tower.convs.0.proj.weight"))
        {
            throw new InvalidDataException(
                "Legacy Florence vision graph weight injection is not numerically equivalent to the native Transformers vision tower. Export the tuned native vision tower and verify its outputs instead.");
        }
        using var checkpoint = new SafetensorsFile(checkpointPath);
        Dictionary<string, string> legacyNames = ReadLegacyNames(provenancePath);
        Dictionary<string, NodeProto> users = model.Graph.Node
            .SelectMany(node => node.Input
                .Where(input => model.Graph.Initializer
                    .Any(initializer => initializer.Name == input))
                .Select(input => new KeyValuePair<string, NodeProto>(
                    input,
                    node)))
            .GroupBy(pair => pair.Key, StringComparer.Ordinal)
            .ToDictionary(
                group => group.Key,
                group => group.First().Value,
                StringComparer.Ordinal);
        int replaced = 0;
        var unresolvedModelWeights = new List<string>();
        foreach (TensorProto initializer in model.Graph.Initializer)
        {
            users.TryGetValue(initializer.Name, out NodeProto? node);
            if (!TryMap(
                initializer,
                node,
                checkpoint,
                legacyNames,
                WeightPrefix(model.Graph),
                out OnnxWeightMapping? mapping))
            {
                if (LooksLikeModelWeight(initializer, node))
                {
                    unresolvedModelWeights.Add(
                        $"{initializer.Name}:{node?.Name ?? string.Empty}");
                }
                continue;
            }

            byte[] bytes = await checkpoint.ReadTensorBytesAsync(
                mapping!.CheckpointName,
                cancellationToken);
            if (mapping.Transpose)
            {
                bytes = TransposeFloat32(
                    bytes,
                    checkpoint.GetTensor(mapping.CheckpointName).Shape);
            }
            initializer.FloatData.Clear();
            initializer.RawData = ByteString.CopyFrom(bytes);
            initializer.ExternalData.Clear();
            initializer.DataLocation = TensorProto.Types.DataLocation.Default;
            replaced++;
        }
        if (unresolvedModelWeights.Count > 0)
        {
            throw new InvalidDataException(
                $"Refusing to emit a partially converted Florence ONNX graph. Unresolved model initializers: {string.Join("; ", unresolvedModelWeights.Take(20))}.");
        }

        string staging = output + ".writing";
        try
        {
            using (var stream = new FileStream(
                staging,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None,
                1024 * 1024,
                FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                model.WriteTo(stream);
                await stream.FlushAsync(cancellationToken);
            }
            File.Move(staging, output);
        }
        finally
        {
            File.Delete(staging);
        }
        return new Florence31OnnxConversionResult(
            output,
            replaced,
            model.Graph.Initializer.Count);
    }

    private static ModelProto LoadModel(string path)
    {
        using var stream = File.OpenRead(path);
        return ModelProto.Parser.ParseFrom(stream);
    }

    private static bool TryMap(
        TensorProto initializer,
        NodeProto? node,
        SafetensorsFile checkpoint,
        Dictionary<string, string> legacyNames,
        string prefix,
        out OnnxWeightMapping? mapping)
    {
        foreach (string candidate in CandidateNames(initializer, node, legacyNames, prefix))
        {
            if (!checkpoint.Tensors.TryGetValue(candidate, out SafeTensorDescriptor? tensor))
            {
                continue;
            }
            long[] onnxShape = initializer.Dims.ToArray();
            bool linearTranspose = node?.OpType == "MatMul" &&
                node.Input.Count > 1 && node.Input[1] == initializer.Name &&
                tensor.Shape.Count == 2;
            if (tensor.DataType != DataType.Float32)
            {
                throw new InvalidDataException($"ONNX conversion requires float32 checkpoint weights: {candidate}.");
            }
            if (!linearTranspose && ShapeMatches(onnxShape, tensor.Shape, transpose: false))
            {
                mapping = new OnnxWeightMapping(candidate, false);
                return true;
            }
            if (ShapeMatches(onnxShape, tensor.Shape, transpose: true))
            {
                mapping = new OnnxWeightMapping(candidate, true);
                return true;
            }
        }
        mapping = null;
        return false;
    }

    private static HashSet<string> CandidateNames(
        TensorProto initializer,
        NodeProto? node,
        Dictionary<string, string> legacyNames,
        string prefix)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        AddNormalized(initializer.Name, names);
        if (node is not null)
        {
            string module = node.Name
                .Trim('/')
                .Replace('/', '.');
            for (int stage = 0; stage < 4; stage++)
            {
                module = module.Replace(
                    $"blocks.{stage}.blocks.{stage}.",
                    $"blocks.{stage}.",
                    StringComparison.Ordinal);
            }
            foreach (string operation in new[] { ".MatMul", ".Gemm", ".Conv", ".Add" })
            {
                if (module.EndsWith(operation, StringComparison.Ordinal))
                {
                    module = module[..^operation.Length];
                    break;
                }
            }
            AddNormalized(module + ".weight", names);
            AddNormalized(module + ".bias", names);
        }
        foreach (string name in names.ToArray())
        {
            if (prefix.Length > 0 && !name.StartsWith("model.", StringComparison.Ordinal))
            {
                names.Add(prefix + name);
            }
            string original = name.StartsWith("model.", StringComparison.Ordinal)
                ? name["model.".Length..]
                : name;
            if (legacyNames.TryGetValue(original, out string? target))
            {
                names.Add(target);
            }
            if (legacyNames.TryGetValue("vision_tower." + original, out target))
            {
                names.Add(target);
            }
            if (name.EndsWith(".lm_head.weight", StringComparison.Ordinal))
            {
                names.Add("model.language_model.shared.weight");
            }
            if (name.Contains("language_model.model.", StringComparison.Ordinal))
            {
                names.Add(name.Replace(
                    "language_model.model.",
                    "model.language_model.",
                    StringComparison.Ordinal));
            }
        }
        return names;
    }

    private static string WeightPrefix(GraphProto graph)
    {
        if (graph.Input.Any(input => input.Name == "encoder_hidden_states"))
        {
            return "model.language_model.decoder.";
        }
        if (graph.Input.Any(input => input.Name == "inputs_embeds"))
        {
            return "model.language_model.encoder.";
        }
        return graph.Input.Any(input => input.Name == "input_ids")
            ? "model.language_model.shared."
            : string.Empty;
    }

    private static Dictionary<string, string> ReadLegacyNames(string? path)
    {
        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        if (path is null)
        {
            return names;
        }
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (JsonProperty tensor in document.RootElement.GetProperty("tensor_manifest").EnumerateObject())
        {
            string original = tensor.Value.GetProperty("from").GetString()
                ?? throw new InvalidDataException("A provenance tensor is missing its original name.");
            names.Add(original, tensor.Name);
        }
        return names;
    }

    private static void AddNormalized(
        string raw,
        HashSet<string> destination)
    {
        if (string.IsNullOrWhiteSpace(raw) ||
            raw.StartsWith("onnx::", StringComparison.Ordinal))
        {
            return;
        }
        string name = raw.Trim('/').Replace('/', '.');
        destination.Add(name);
        if (name.StartsWith("model.", StringComparison.Ordinal))
        {
            destination.Add(name);
            return;
        }
        if (name.StartsWith("language_model.model.", StringComparison.Ordinal))
        {
            destination.Add("model.language_model." + name["language_model.model.".Length..]);
            return;
        }
        if (name.StartsWith("language_model.", StringComparison.Ordinal))
        {
            destination.Add("model." + name);
            return;
        }
        if (name.StartsWith("vision_tower.", StringComparison.Ordinal))
        {
            destination.Add("model." + name);
            return;
        }
        if (name.StartsWith("image_projection", StringComparison.Ordinal) ||
            name.StartsWith("image_proj_norm", StringComparison.Ordinal))
        {
            destination.Add("model.multi_modal_projector." + name);
            return;
        }
        if (name.StartsWith("lm_head", StringComparison.Ordinal))
        {
            destination.Add("model.language_model.shared.weight");
            return;
        }
        destination.Add(name);
        destination.Add("model." + name);
    }

    private static bool ShapeMatches(
        long[] onnx,
        IReadOnlyList<long> checkpoint,
        bool transpose) =>
        onnx.Length == checkpoint.Count &&
        (transpose
            ? checkpoint.Reverse().SequenceEqual(onnx)
            : checkpoint.SequenceEqual(onnx));

    private static bool LooksLikeModelWeight(
        TensorProto initializer,
        NodeProto? node) =>
        initializer.Dims.Count > 0 &&
        initializer.DataType == 1 &&
        (node?.OpType is "MatMul" or "Gemm" or "Conv" ||
         initializer.Name is "weight" or "bias" ||
         (!initializer.Name.StartsWith('/') &&
          !initializer.Name.StartsWith("onnx::", StringComparison.Ordinal) &&
          (initializer.Name.EndsWith(".weight", StringComparison.Ordinal) ||
           initializer.Name.EndsWith(".bias", StringComparison.Ordinal))));

    private static byte[] TransposeFloat32(
        byte[] bytes,
        IReadOnlyList<long> shape)
    {
        if (shape.Count != 2)
        {
            throw new InvalidDataException(
                "Only rank-two float32 weights can be transposed into ONNX.");
        }
        int rows = checked((int)shape[0]);
        int columns = checked((int)shape[1]);
        float[] source = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        float[] output = new float[checked(rows * columns)];
        for (int row = 0; row < rows; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                output[(column * rows) + row] = source[(row * columns) + column];
            }
        }
        return MemoryMarshal.AsBytes(output.AsSpan()).ToArray();
    }

    private sealed record OnnxWeightMapping(
        string CheckpointName,
        bool Transpose);
}

public sealed record Florence31OnnxAnalysis(
    string Path,
    IReadOnlyList<Florence31OnnxMapping> Mapped,
    IReadOnlyList<Florence31OnnxInitializer> Unmatched);

public sealed record Florence31OnnxMapping(
    string Initializer,
    string CheckpointTensor,
    long[] OnnxShape,
    long[] CheckpointShape,
    bool Transpose);

public sealed record Florence31OnnxInitializer(
    string Name,
    int DataType,
    long[] Shape,
    string Consumer);

public sealed record Florence31OnnxConversionResult(
    string Path,
    int ReplacedInitializers,
    int TotalInitializers);
