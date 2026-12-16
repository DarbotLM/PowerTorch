using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace PowerTorch.Serialization;

public static class Florence31CheckpointConverter
{
    private static readonly JsonSerializerOptions JsonOptions =
        new(JsonSerializerDefaults.Web);

    public static async ValueTask<Florence31ConversionResult> ConvertAsync(
        string sourcePath,
        string provenancePath,
        string outputPath,
        CancellationToken cancellationToken = default)
    {
        string source = Path.GetFullPath(sourcePath);
        string provenance = Path.GetFullPath(provenancePath);
        string output = Path.GetFullPath(outputPath);
        if (File.Exists(output))
        {
            throw new IOException($"The conversion output already exists: {output}");
        }
        Directory.CreateDirectory(
            Path.GetDirectoryName(output) ??
            throw new InvalidOperationException("The conversion output has no directory."));
        ConversionPlan plan = await ReadPlanAsync(
            provenance,
            cancellationToken);
        string staging = output + ".writing";
        try
        {
            File.Delete(staging);
            using var checkpoint = new SafetensorsFile(source);
            ValidatePlan(checkpoint, plan);
            await WriteConvertedAsync(
                checkpoint,
                plan,
                staging,
                cancellationToken);
            File.Move(staging, output);
            return new Florence31ConversionResult(
                output,
                plan.Tensors.Length,
                plan.Tensors.Sum(item => item.OutputByteLength));
        }
        finally
        {
            File.Delete(staging);
        }
    }

    public static async ValueTask<Florence31ParityResult> VerifyParityAsync(
        string expectedPath,
        string actualPath,
        CancellationToken cancellationToken = default)
    {
        using var expected = new SafetensorsFile(expectedPath);
        using var actual = new SafetensorsFile(actualPath);
        if (!expected.Tensors.Keys
            .Order(StringComparer.Ordinal)
            .SequenceEqual(
                actual.Tensors.Keys.Order(StringComparer.Ordinal),
                StringComparer.Ordinal))
        {
            throw new InvalidDataException(
                "Florence checkpoints do not contain the same tensor names.");
        }
        long bytes = 0;
        int tensors = 0;
        foreach (string name in expected.Tensors.Keys.Order(StringComparer.Ordinal))
        {
            SafeTensorDescriptor descriptor = expected.GetTensor(name);
            if (!await expected.TensorBytesEqualAsync(
                actual,
                name,
                cancellationToken))
            {
                throw new InvalidDataException(
                    $"Florence checkpoint tensor '{name}' does not match.");
            }
            bytes = checked(bytes + descriptor.ByteLength);
            tensors++;
        }
        return new Florence31ParityResult(
            tensors,
            bytes,
            Path.GetFullPath(expectedPath),
            Path.GetFullPath(actualPath));
    }

    private static async ValueTask WriteConvertedAsync(
        SafetensorsFile source,
        ConversionPlan plan,
        string output,
        CancellationToken cancellationToken)
    {
        using var stream = new FileStream(
            output,
            FileMode.CreateNew,
            FileAccess.Write,
            FileShare.None,
            1024 * 1024,
            FileOptions.Asynchronous | FileOptions.SequentialScan);
        var entries = new Dictionary<string, object>(
            plan.Tensors.Length + 1,
            StringComparer.Ordinal);
        entries["__metadata__"] = new
        {
            format = "pt",
            converter = "PowerTorch.Florence31CheckpointConverter",
            source = plan.SourceBase + "/" + plan.SourcePath,
        };
        long offset = 0;
        foreach (ConversionTensor tensor in plan.Tensors)
        {
            long end = checked(offset + tensor.OutputByteLength);
            entries[tensor.TargetName] = new
            {
                dtype = tensor.DataType,
                shape = tensor.TargetShape,
                data_offsets = new[] { offset, end },
            };
            offset = end;
        }
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(
            entries,
            JsonOptions);
        byte[] length = new byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(
            length,
            checked((ulong)header.Length));
        await stream.WriteAsync(length, cancellationToken);
        await stream.WriteAsync(header, cancellationToken);

        foreach (ConversionTensor tensor in plan.Tensors)
        {
            if (tensor.Transposed)
            {
                byte[] bytes = await source.ReadTensorBytesAsync(
                    tensor.SourceName,
                    cancellationToken);
                WriteTransposedFloat32(
                    stream,
                    bytes,
                    tensor.SourceShape,
                    cancellationToken);
            }
            else
            {
                await source.CopyTensorToAsync(
                    tensor.SourceName,
                    stream,
                    cancellationToken);
            }
        }
        await stream.FlushAsync(cancellationToken);
    }

    private static void WriteTransposedFloat32(
        Stream stream,
        byte[] bytes,
        long[] sourceShape,
        CancellationToken cancellationToken)
    {
        if (sourceShape.Length != 2 || sourceShape.Any(dimension => dimension <= 0))
        {
            throw new InvalidDataException(
                "Only positive-rank-two tensors can be transposed.");
        }
        int rows = checked((int)sourceShape[0]);
        int columns = checked((int)sourceShape[1]);
        if (bytes.LongLength != checked((long)rows * columns * sizeof(float)))
        {
            throw new InvalidDataException(
                "The transposed tensor byte length does not match its shape.");
        }
        ReadOnlySpan<float> source = MemoryMarshal.Cast<byte, float>(bytes);
        Span<float> outputColumn = new float[rows];
        Span<byte> encoded = MemoryMarshal.AsBytes(outputColumn);
        for (int column = 0; column < columns; column++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int rowIndex = 0; rowIndex < rows; rowIndex++)
            {
                outputColumn[rowIndex] = source[(rowIndex * columns) + column];
            }
            stream.Write(encoded[..checked(rows * sizeof(float))]);
        }
    }

    private static void ValidatePlan(SafetensorsFile source, ConversionPlan plan)
    {
        int expectedOutput = plan.Counts?.Written ?? plan.Tensors.Length;
        if (plan.Tensors.Length != expectedOutput)
        {
            throw new InvalidDataException(
                $"Provenance declares {expectedOutput} tensors, but the manifest has {plan.Tensors.Length}.");
        }
        var sourceNames = plan.Tensors
            .Select(tensor => tensor.SourceName)
            .ToHashSet(StringComparer.Ordinal);
        foreach (string dropped in plan.DroppedNames)
        {
            sourceNames.Add(dropped);
        }
        var missing = sourceNames
            .Where(name => !source.Tensors.ContainsKey(name))
            .ToArray();
        if (missing.Length > 0)
        {
            throw new InvalidDataException(
                $"Source checkpoint is missing provenance tensors: {string.Join(", ", missing)}.");
        }
        var unaccounted = source.Tensors.Keys
            .Where(name => !sourceNames.Contains(name))
            .ToArray();
        if (unaccounted.Length > 0)
        {
            throw new InvalidDataException(
                $"Source checkpoint has unaccounted tensors: {string.Join(", ", unaccounted)}.");
        }
        foreach (ConversionTensor tensor in plan.Tensors)
        {
            SafeTensorDescriptor sourceTensor = source.GetTensor(tensor.SourceName);
            if (sourceTensor.DataType != DataType.Float32 ||
                sourceTensor.Shape.SequenceEqual(tensor.SourceShape) is false)
            {
                throw new InvalidDataException(
                    $"Tensor '{tensor.SourceName}' does not match provenance dtype/shape.");
            }
        }
    }

    private static async ValueTask<ConversionPlan> ReadPlanAsync(
        string path,
        CancellationToken cancellationToken)
    {
        byte[] bytes = await File.ReadAllBytesAsync(path, cancellationToken);
        using var document = JsonDocument.Parse(bytes);
        JsonElement root = document.RootElement;
        JsonElement manifest = root.GetProperty("tensor_manifest");
        var tensors = new List<ConversionTensor>(manifest.EnumerateObject().Count());
        foreach (JsonProperty property in manifest.EnumerateObject())
        {
            JsonElement value = property.Value;
            long[] targetShape = value.GetProperty("shape")
                .EnumerateArray()
                .Select(item => item.GetInt64())
                .ToArray();
            bool transposed = value.TryGetProperty("transposed", out JsonElement item) &&
                item.GetBoolean();
            long[] sourceShape = ReadShape(
                value,
                "from_shape",
                transposed
                    ? targetShape.Reverse().ToArray()
                    : targetShape);
            string dataType = value.GetProperty("dtype").GetString() switch
            {
                "torch.float32" => "F32",
                null => throw new InvalidDataException(
                    "Florence tensor dtype is missing."),
                string dtype => throw new InvalidDataException(
                    $"Unsupported Florence conversion dtype '{dtype}'."),
            };
            long elementCount = targetShape.Length == 0
                ? 1
                : targetShape.Aggregate(1L, (count, dimension) => checked(count * dimension));
            tensors.Add(new ConversionTensor(
                property.Name,
                value.GetProperty("from").GetString()!,
                dataType,
                sourceShape,
                targetShape,
                transposed,
                checked(elementCount * sizeof(float))));
        }
        string[] dropped = root.GetProperty("dropped")
            .EnumerateArray()
            .Select(item => item.GetProperty("key").GetString()!)
            .ToArray();
        ConversionCounts counts = new(
            root.GetProperty("counts").GetProperty("source_tensors").GetInt32(),
            root.GetProperty("counts").GetProperty("written_tensors").GetInt32(),
            root.GetProperty("counts").GetProperty("dropped").GetInt32());
        return new ConversionPlan(
            root.GetProperty("source").GetProperty("base").GetString()!,
            root.GetProperty("source").GetProperty("path").GetString()!,
            tensors.ToArray(),
            dropped,
            counts);
    }

    private static long[] ReadShape(
        JsonElement value,
        string propertyName,
        long[] fallback)
    {
        return value.TryGetProperty(propertyName, out JsonElement found)
            ? found.EnumerateArray().Select(item => item.GetInt64()).ToArray()
            : fallback;
    }

    private sealed record ConversionPlan(
        string SourceBase,
        string SourcePath,
        ConversionTensor[] Tensors,
        string[] DroppedNames,
        ConversionCounts? Counts);

    private sealed record ConversionCounts(
        int Source,
        int Written,
        int Dropped);

    private sealed record ConversionTensor(
        string TargetName,
        string SourceName,
        string DataType,
        long[] SourceShape,
        long[] TargetShape,
        bool Transposed,
        long OutputByteLength);
}

public sealed record Florence31ConversionResult(
    string Path,
    int TensorCount,
    long ByteLength);

public sealed record Florence31ParityResult(
    int TensorCount,
    long TensorBytes,
    string ExpectedPath,
    string ActualPath);
