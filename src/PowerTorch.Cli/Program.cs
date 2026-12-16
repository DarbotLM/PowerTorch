using System.Text.Json;
using PowerTorch;
using PowerTorch.Core;
using PowerTorch.Serialization;
using PowerTorch.Vision;
using OpenCvSharp;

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
    "ocr-run" => RunOcr(args),
    "florence-run" => RunFlorence(args),
    "florence-tokenize" => TokenizeFlorence(args),
    "florence-convert" => ConvertFlorence(args),
    "florence-verify" => VerifyFlorence(args),
    "florence-onnx-analyze" => AnalyzeFlorenceOnnx(args),
    "florence-onnx-convert" => ConvertFlorenceOnnx(args),
    _ => WriteUsage(),
};

static int ConvertFlorence(string[] args)
{
    try
    {
        if (args.Length != 4)
        {
            throw new ArgumentException(
                "florence-convert requires source, provenance, and output paths.");
        }

        Florence31ConversionResult result =
            Florence31CheckpointConverter.ConvertAsync(
                args[1],
                args[2],
                args[3])
                .AsTask()
                .GetAwaiter()
                .GetResult();
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int VerifyFlorence(string[] args)
{
    try
    {
        if (args.Length != 3)
        {
            throw new ArgumentException(
                "florence-verify requires expected and actual checkpoint paths.");
        }
        Florence31ParityResult result =
            Florence31CheckpointConverter.VerifyParityAsync(args[1], args[2])
                .AsTask()
                .GetAwaiter()
                .GetResult();
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int AnalyzeFlorenceOnnx(string[] args)
{
    try
    {
        if (args.Length != 3 && (args.Length != 5 || args[3] != "--provenance"))
        {
            throw new ArgumentException(
                "florence-onnx-analyze requires ONNX and checkpoint paths, optionally --provenance <path>.");
        }
        Florence31OnnxAnalysis result =
            Florence31OnnxConverter.Analyze(
                args[1],
                args[2],
                provenancePath: Option(args, "--provenance"));
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int ConvertFlorenceOnnx(string[] args)
{
    try
    {
        if (args.Length != 4 && (args.Length != 6 || args[4] != "--provenance"))
        {
            throw new ArgumentException(
                "florence-onnx-convert requires ONNX, checkpoint, and output paths, optionally --provenance <path>.");
        }
        Florence31OnnxConversionResult result =
            Florence31OnnxConverter.ConvertAsync(args[1], args[2], args[3],
                provenancePath: Option(args, "--provenance"))
                .AsTask()
                .GetAwaiter()
                .GetResult();
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int RunOcr(string[] args)
{
    try
    {
        string executableDirectory = AppContext.BaseDirectory;
        string detector = Option(args, "--detector")
            ?? Path.Combine(
                executableDirectory,
                "models",
                "rapidocr",
                "PP-OCRv6_det_small.onnx");
        string recognizer = Option(args, "--recognizer")
            ?? Path.Combine(
                executableDirectory,
                "models",
                "rapidocr",
                "PP-OCRv6_rec_small.onnx");
        string? classifier = Option(args, "--classifier")
            ?? Path.Combine(
                executableDirectory,
                "models",
                "rapidocr",
                "ch_ppocr_mobile_v2.0_cls_mobile.onnx");
        if (!File.Exists(classifier!))
        {
            classifier = null;
        }
        using var engine = new RapidOcrEngine(
            detector,
            recognizer,
            classifier);
        RapidOcrResult result = engine.RecognizeFile(args[1]);
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int RunFlorence(string[] args)
{
    try
    {
        string modelDirectory = args[1];
        string imagePath = args[2];
        using var image = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (image.Empty())
        {
            throw new InvalidDataException($"Image '{imagePath}' could not be decoded.");
        }

        int maxTokens = int.TryParse(
            Option(args, "--max-new-tokens"),
            System.Globalization.CultureInfo.InvariantCulture,
            out int parsed)
                ? parsed
                : 64;
        using var engine = new FlorenceOnnxEngine(
            modelDirectory,
            new FlorenceGenerationOptions(MaxNewTokens: maxTokens));
        string task = Option(args, "--task") ?? "caption";
        FlorenceGenerationResult result = task.ToLowerInvariant() switch
        {
            "detailed-caption" => engine.GenerateDetailedCaption(image),
            "caption" => engine.GenerateCaption(image),
            "icon-caption" => engine.GenerateOmniParserIconCaption(image),
            _ => engine.Generate(image, task),
        };
        Console.WriteLine(JsonSerializer.Serialize(result, CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static int TokenizeFlorence(string[] args)
{
    try
    {
        if (args.Length != 3)
        {
            throw new ArgumentException(
                "florence-tokenize requires a model directory and text.");
        }
        using var tokenizer = new FlorenceTokenizer(
            Path.Combine(args[1], "tokenizer.json"));
        int[] ids = tokenizer.Encode(args[2]).ToArray();
        Console.WriteLine(JsonSerializer.Serialize(
            new
            {
                ids,
                decoded = tokenizer.Decode(ids),
            },
            CliJson.Options));
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception);
        return runtimeExitCode;
    }
}

static string? Option(string[] args, string name)
{
    int index = Array.FindIndex(args, value => value == name);
    return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
}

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
    Console.Error.WriteLine(
        "       PowerTorch.Cli ocr-run <image> [--detector path] [--recognizer path] [--classifier path]");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-run <model-directory> <image> [--task caption|icon-caption|detailed-caption|prompt]");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-tokenize <model-directory> <text>");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-convert <source.safetensors> <provenance.json> <output.safetensors>");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-verify <expected.safetensors> <actual.safetensors>");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-onnx-analyze <graph.onnx> <florence31.safetensors> [--provenance path]");
    Console.Error.WriteLine(
        "       PowerTorch.Cli florence-onnx-convert <graph.onnx> <florence31.safetensors> <output.onnx>");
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
