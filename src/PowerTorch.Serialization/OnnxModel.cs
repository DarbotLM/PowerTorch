using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PowerTorch.Core;
using PowerTensor = PowerTorch.Core.Tensor;

namespace PowerTorch.Serialization;

public sealed class OnnxModel : IDisposable
{
    private readonly SessionOptions _options;
    private readonly InferenceSession _session;
    private bool _disposed;

    private OnnxModel(
        string path,
        SessionOptions options,
        InferenceSession session,
        bool directMLRequested,
        string requestedProvider)
    {
        Path = System.IO.Path.GetFullPath(path);
        _options = options;
        _session = session;
        DirectMLRequested = directMLRequested;
        RequestedProvider = requestedProvider;
    }

    public string Path { get; }

    public bool DirectMLRequested { get; }

    public string RequestedProvider { get; }

    public OnnxModelInfo Metadata
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var model = _session.ModelMetadata;
            return new OnnxModelInfo(
                Path,
                model.ProducerName,
                model.GraphName,
                model.Domain,
                model.Version,
                DirectMLRequested,
                RequestedProvider,
                CreateNodes(_session.InputMetadata),
                CreateNodes(_session.OutputMetadata),
                new Dictionary<string, string>(
                    model.CustomMetadataMap,
                    StringComparer.Ordinal));
        }
    }

    public IReadOnlyDictionary<string, PowerTensor> Run(
        IReadOnlyDictionary<string, PowerTensor> inputs,
        OnnxRunOptions? runOptions = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        runOptions ??= new OnnxRunOptions();
        ValidateRunLimits(runOptions);

        long aggregateInputBytes = 0;
        var onnxInputs = new List<NamedOnnxValue>(inputs.Count);
        foreach ((string name, PowerTensor tensor) in inputs)
        {
            if (string.IsNullOrWhiteSpace(name))
            {
                throw new ArgumentException("ONNX input names cannot be empty.", nameof(inputs));
            }
            if (!_session.InputMetadata.ContainsKey(name))
            {
                throw new ArgumentException(
                    $"ONNX model '{Path}' has no input named '{name}'.",
                    nameof(inputs));
            }
            aggregateInputBytes = checked(aggregateInputBytes + tensor.Descriptor.ByteLength);
            if (aggregateInputBytes > runOptions.MaximumInputBytes)
            {
                throw new PowerTorchException(
                    PowerTorchErrorCategory.Allocation,
                    $"ONNX inputs exceed the {runOptions.MaximumInputBytes}-byte limit.");
            }
            onnxInputs.Add(ToOnnxInput(name, tensor));
        }

        string[] outputNames = runOptions.OutputNames?.ToArray()
            ?? _session.OutputMetadata.Keys.ToArray();
        using var options = new RunOptions();
        using var registration = cancellationToken.Register(
            static state => ((RunOptions)state!).Terminate = true,
            options);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs =
            _session.Run(onnxInputs, outputNames, options);
        cancellationToken.ThrowIfCancellationRequested();

        long aggregateOutputBytes = 0;
        var results = new Dictionary<string, PowerTensor>(
            outputs.Count,
            StringComparer.Ordinal);
        try
        {
            foreach (DisposableNamedOnnxValue output in outputs)
            {
                aggregateOutputBytes = checked(
                    aggregateOutputBytes + GetOnnxOutputByteLength(output));
                if (aggregateOutputBytes > runOptions.MaximumOutputBytes)
                {
                    throw new PowerTorchException(
                        PowerTorchErrorCategory.Allocation,
                        $"ONNX outputs exceed the {runOptions.MaximumOutputBytes}-byte limit.");
                }
                PowerTensor tensor = FromOnnxOutput(output);
                try
                {
                    results.Add(output.Name, tensor);
                }
                catch
                {
                    tensor.Dispose();
                    throw;
                }
            }
            return results;
        }
        catch
        {
            foreach (PowerTensor tensor in results.Values)
            {
                tensor.Dispose();
            }
            throw;
        }
    }

    public static OnnxModel Open(
        string path,
        bool useDirectML = true,
        int adapterIndex = 0)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            throw new FileNotFoundException("The ONNX model was not found.", path);
        }
        ArgumentOutOfRangeException.ThrowIfNegative(adapterIndex);

        var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
        };
        string provider;
        bool requestedDirectML = false;
        try
        {
            string[] availableProviders = OrtEnv.Instance().GetAvailableProviders();
            if (useDirectML && availableProviders.Contains("DmlExecutionProvider", StringComparer.Ordinal))
            {
                options.AppendExecutionProvider_DML(adapterIndex);
                requestedDirectML = true;
                provider = "DmlExecutionProvider";
            }
            else
            {
                options.AppendExecutionProvider_CPU();
                provider = "CPUExecutionProvider";
            }

            var session = new InferenceSession(path, options);
            return new OnnxModel(path, options, session, requestedDirectML, provider);
        }
        catch
        {
            options.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _session.Dispose();
        _options.Dispose();
    }

    private static OnnxTensorDescriptor[] CreateNodes(
        IReadOnlyDictionary<string, NodeMetadata> nodes) =>
        nodes.Select(pair => new OnnxTensorDescriptor(
            pair.Key,
            pair.Value.IsTensor,
            pair.Value.ElementType.FullName ?? pair.Value.ElementType.Name,
            pair.Value.Dimensions.Select(dimension => (long)dimension).ToArray(),
            pair.Value.SymbolicDimensions))
        .ToArray();

    private static NamedOnnxValue ToOnnxInput(string name, PowerTensor tensor)
    {
        if (!tensor.IsHostResident || !tensor.IsContiguous)
        {
            throw new PowerTorchException(
                PowerTorchErrorCategory.Unsupported,
                $"ONNX input '{name}' must be contiguous host-managed memory.");
        }

        int[] dimensions = ToOnnxDimensions(name, tensor.Shape);
        return tensor.DataType switch
        {
            DataType.Bool => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<bool>(tensor.AsSpan<bool>().ToArray(), dimensions)),
            DataType.UInt8 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<byte>(tensor.AsSpan<byte>().ToArray(), dimensions)),
            DataType.Int8 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<sbyte>(tensor.AsSpan<sbyte>().ToArray(), dimensions)),
            DataType.Int16 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<short>(tensor.AsSpan<short>().ToArray(), dimensions)),
            DataType.Int32 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<int>(tensor.AsSpan<int>().ToArray(), dimensions)),
            DataType.Int64 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<long>(tensor.AsSpan<long>().ToArray(), dimensions)),
            DataType.Float16 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<Half>(tensor.AsSpan<Half>().ToArray(), dimensions)),
            DataType.Float32 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<float>(tensor.AsSpan<float>().ToArray(), dimensions)),
            DataType.Float64 => NamedOnnxValue.CreateFromTensor(
                name,
                new DenseTensor<double>(tensor.AsSpan<double>().ToArray(), dimensions)),
            _ => throw new PowerTorchException(
                PowerTorchErrorCategory.Unsupported,
                $"ONNX input '{name}' has unsupported dtype {tensor.DataType}."),
        };
    }

    private static PowerTensor FromOnnxOutput(DisposableNamedOnnxValue output)
    {
        PowerTensor FromArray<T>(TensorElementType elementType)
            where T : unmanaged =>
            output.AsTensor<T>() is not Tensor<T> tensor
                ? throw new PowerTorchException(
                    PowerTorchErrorCategory.Serialization,
                    $"ONNX output '{output.Name}' did not contain a {elementType} tensor.")
                : TensorFactory.FromRawBytes(
                    OnnxDataType(elementType),
                    tensor.Dimensions.ToArray().Select(dimension => (long)dimension),
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                        tensor.ToArray().AsSpan()));

        return output.ElementType switch
        {
            TensorElementType.Bool => FromArray<bool>(TensorElementType.Bool),
            TensorElementType.UInt8 => FromArray<byte>(TensorElementType.UInt8),
            TensorElementType.Int8 => FromArray<sbyte>(TensorElementType.Int8),
            TensorElementType.Int16 => FromArray<short>(TensorElementType.Int16),
            TensorElementType.Int32 => FromArray<int>(TensorElementType.Int32),
            TensorElementType.Int64 => FromArray<long>(TensorElementType.Int64),
            TensorElementType.Float16 => FromArray<Half>(TensorElementType.Float16),
            TensorElementType.Float => FromArray<float>(TensorElementType.Float),
            TensorElementType.Double => FromArray<double>(TensorElementType.Double),
            _ => throw new PowerTorchException(
                PowerTorchErrorCategory.Unsupported,
                $"ONNX output '{output.Name}' has unsupported element type {output.ElementType}."),
        };
    }

    private static long GetOnnxOutputByteLength(DisposableNamedOnnxValue output)
    {
        int[] dimensions = output.ElementType switch
        {
            TensorElementType.Bool => output.AsTensor<bool>().Dimensions.ToArray(),
            TensorElementType.UInt8 => output.AsTensor<byte>().Dimensions.ToArray(),
            TensorElementType.Int8 => output.AsTensor<sbyte>().Dimensions.ToArray(),
            TensorElementType.Int16 => output.AsTensor<short>().Dimensions.ToArray(),
            TensorElementType.Int32 => output.AsTensor<int>().Dimensions.ToArray(),
            TensorElementType.Int64 => output.AsTensor<long>().Dimensions.ToArray(),
            TensorElementType.Float16 => output.AsTensor<Half>().Dimensions.ToArray(),
            TensorElementType.Float => output.AsTensor<float>().Dimensions.ToArray(),
            TensorElementType.Double => output.AsTensor<double>().Dimensions.ToArray(),
            _ => throw new PowerTorchException(
                PowerTorchErrorCategory.Unsupported,
                $"ONNX output '{output.Name}' has unsupported element type {output.ElementType}."),
        };

        long elementCount = 1;
        foreach (int dimension in dimensions)
        {
            elementCount = checked(elementCount * dimension);
        }
        return checked(
            elementCount * DataTypeInfo.ElementSize(OnnxDataType(output.ElementType)));
    }

    private static DataType OnnxDataType(TensorElementType elementType) =>
        elementType switch
        {
            TensorElementType.Bool => DataType.Bool,
            TensorElementType.UInt8 => DataType.UInt8,
            TensorElementType.Int8 => DataType.Int8,
            TensorElementType.Int16 => DataType.Int16,
            TensorElementType.Int32 => DataType.Int32,
            TensorElementType.Int64 => DataType.Int64,
            TensorElementType.Float16 => DataType.Float16,
            TensorElementType.Float => DataType.Float32,
            TensorElementType.Double => DataType.Float64,
            _ => throw new ArgumentOutOfRangeException(
                nameof(elementType),
                elementType,
                "Unsupported ONNX tensor element type."),
        };

    private static int[] ToOnnxDimensions(string name, IReadOnlyList<long> dimensions)
    {
        var result = new int[dimensions.Count];
        for (int index = 0; index < dimensions.Count; index++)
        {
            if (dimensions[index] is < 0 or > int.MaxValue)
            {
                throw new PowerTorchException(
                    PowerTorchErrorCategory.ShapeMismatch,
                    $"ONNX input '{name}' dimension {dimensions[index]} is outside the supported range.");
            }
            result[index] = checked((int)dimensions[index]);
        }
        return result;
    }

    private static void ValidateRunLimits(OnnxRunOptions options)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaximumInputBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaximumOutputBytes);
    }
}

public sealed record OnnxRunOptions(
    long MaximumInputBytes = 1_000_000_000,
    long MaximumOutputBytes = 1_000_000_000,
    IReadOnlyList<string>? OutputNames = null);

public sealed record OnnxTensorDescriptor(
    string Name,
    bool IsTensor,
    string ElementType,
    IReadOnlyList<long> Dimensions,
    IReadOnlyList<string> SymbolicDimensions);

public sealed record OnnxModelInfo(
    string Path,
    string Producer,
    string GraphName,
    string Domain,
    long Version,
    bool DirectMLRequested,
    string RequestedProvider,
    IReadOnlyList<OnnxTensorDescriptor> Inputs,
    IReadOnlyList<OnnxTensorDescriptor> Outputs,
    IReadOnlyDictionary<string, string> CustomMetadata);
