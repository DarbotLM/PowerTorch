using System.Text.Json;
using PowerTorch;
using PowerTorch.Core;
using PowerTorch.Serialization;

const int usageExitCode = 2;
const int runtimeExitCode = 3;

if (args.Length < 2)
{
    return WriteUsage();
}

return args[0] switch
{
    "onnx-inspect" => InspectOnnx(args),
    "onnx-run" => RunOnnx(args),
    _ => WriteUsage(),
};

static int InspectOnnx(string[] args)
{
    try
    {
        (bool cpu, int adapterIndex) = ParseBackendOptions(args);
        using var model = OnnxModel.Open(
            args[1],
            useDirectML: !cpu,
            adapterIndex: adapterIndex);
        Console.WriteLine(JsonSerializer.Serialize(
            model.Metadata,
            CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int RunOnnx(string[] args)
{
    try
    {
        (bool cpu, int adapterIndex) = ParseBackendOptions(args);
        string json = Console.In.ReadToEnd();
        OnnxRunRequest? request = JsonSerializer.Deserialize<OnnxRunRequest>(
            json,
            CliJson.Options);
        if (request is null || request.Inputs.Count == 0)
        {
            throw new InvalidDataException("ONNX run input must contain at least one tensor.");
        }
        if (request.MaximumInputBytes is <= 0 or > int.MaxValue ||
            request.MaximumOutputBytes is <= 0 or > int.MaxValue)
        {
            throw new InvalidDataException(
                $"ONNX byte limits must be between 1 and {int.MaxValue}.");
        }

        var inputs = new Dictionary<string, Tensor>(request.Inputs.Count, StringComparer.Ordinal);
        try
        {
            long aggregateInputBytes = 0;
            foreach (OnnxTransportTensor item in request.Inputs)
            {
                if (string.IsNullOrWhiteSpace(item.Name) ||
                    !Enum.TryParse<DataType>(item.DataType, out DataType dataType))
                {
                    throw new InvalidDataException(
                        $"ONNX input '{item.Name}' has invalid name or dtype '{item.DataType}'.");
                }
                if (item.Shape.Any(dimension => dimension < 0))
                {
                    throw new InvalidDataException(
                        $"ONNX input '{item.Name}' contains a negative dimension.");
                }
                long encodedLimit = checked(
                    (request.MaximumInputBytes + 2L) / 3L * 4L);
                if (item.DataBase64.Length > encodedLimit)
                {
                    throw new InvalidDataException(
                        $"ONNX input '{item.Name}' exceeds the encoded byte limit.");
                }
                byte[] bytes = Convert.FromBase64String(item.DataBase64);
                aggregateInputBytes = checked(aggregateInputBytes + bytes.Length);
                if (aggregateInputBytes > request.MaximumInputBytes)
                {
                    throw new InvalidDataException(
                        $"ONNX inputs exceed the {request.MaximumInputBytes}-byte limit.");
                }
                inputs.Add(
                    item.Name,
                    TensorFactory.FromRawBytes(dataType, item.Shape, bytes));
            }

            using var model = OnnxModel.Open(
                args[1],
                useDirectML: !cpu,
                adapterIndex: adapterIndex);
            IReadOnlyDictionary<string, Tensor> outputs = model.Run(
                inputs,
                new OnnxRunOptions(
                    request.MaximumInputBytes,
                    request.MaximumOutputBytes,
                    request.OutputNames));
            try
            {
                var response = new OnnxRunResponse(
                    outputs.Select(pair => ToTransport(pair.Key, pair.Value)).ToArray());
                Console.WriteLine(JsonSerializer.Serialize(
                    response,
                    CliJson.Options));
                return 0;
            }
            finally
            {
                foreach (Tensor output in outputs.Values)
                {
                    output.Dispose();
                }
            }
        }
        finally
        {
            foreach (Tensor input in inputs.Values)
            {
                input.Dispose();
            }
        }
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static (bool Cpu, int AdapterIndex) ParseBackendOptions(string[] args)
{
    bool cpu = false;
    int adapterIndex = 0;
    bool adapterSpecified = false;
    for (int index = 2; index < args.Length; index++)
    {
        switch (args[index])
        {
            case "--cpu" when !cpu:
                cpu = true;
                break;
            case "--cpu":
                throw new ArgumentException("--cpu cannot be specified more than once.");
            case "--adapter" when !adapterSpecified:
                if (index + 1 >= args.Length ||
                    !int.TryParse(
                        args[++index],
                        System.Globalization.CultureInfo.InvariantCulture,
                        out adapterIndex) ||
                    adapterIndex < 0)
                {
                    throw new ArgumentException("--adapter requires a non-negative integer.");
                }
                adapterSpecified = true;
                break;
            case "--adapter":
                throw new ArgumentException("--adapter cannot be specified more than once.");
            default:
                throw new ArgumentException($"Unknown option '{args[index]}'.");
        }
    }
    if (cpu && adapterSpecified)
    {
        throw new ArgumentException("--cpu and --adapter cannot be combined.");
    }
    return (cpu, adapterIndex);
}

static OnnxTransportTensor ToTransport(string name, Tensor tensor) =>
    new(
        name,
        tensor.DataType.ToString(),
        tensor.Shape.ToArray(),
        Convert.ToBase64String(tensor.CopyHostBytes()));

static int WriteUsage()
{
    Console.Error.WriteLine(
        "usage: PowerTorch.Cli onnx-inspect <model.onnx> [--cpu] [--adapter N]");
    Console.Error.WriteLine(
        "       PowerTorch.Cli onnx-run <model.onnx> [--cpu] [--adapter N] < request.json");
    return usageExitCode;
}

internal sealed record OnnxRunRequest(
    IReadOnlyList<OnnxTransportTensor> Inputs,
    IReadOnlyList<string>? OutputNames = null,
    long MaximumInputBytes = 1_000_000_000,
    long MaximumOutputBytes = 1_000_000_000);

internal sealed record OnnxRunResponse(IReadOnlyList<OnnxTransportTensor> Outputs);

internal sealed record OnnxTransportTensor(
    string Name,
    string DataType,
    long[] Shape,
    string DataBase64);

internal static class CliJson
{
    internal static JsonSerializerOptions Options { get; } =
        new(JsonSerializerDefaults.Web);
}
