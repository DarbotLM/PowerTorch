using OpenCvSharp;
using PowerTorch.Core;
using PowerTorch.Serialization;

namespace PowerTorch.Vision;

public sealed record FlorenceGenerationResult(
    string Text,
    string Prompt,
    IReadOnlyList<int> TokenIds,
    TimeSpan Elapsed);

public sealed record FlorenceGenerationOptions(
    int MaxNewTokens = 64,
    long MaximumInputBytes = 2_000_000_000,
    long MaximumOutputBytes = 2_000_000_000);

public sealed class FlorenceOnnxEngine : IDisposable
{

    private readonly OnnxModel _vision;
    private readonly OnnxModel _embeddings;
    private readonly OnnxModel _encoder;
    private readonly OnnxModel _decoderInitial;
    private readonly FlorenceTokenizer _tokenizer;
    private readonly FlorenceGenerationOptions _options;

    public FlorenceOnnxEngine(
        string modelDirectory,
        FlorenceGenerationOptions? options = null)
    {
        if (string.IsNullOrWhiteSpace(modelDirectory) ||
            !Directory.Exists(modelDirectory))
        {
            throw new DirectoryNotFoundException(
                $"Florence ONNX model directory '{modelDirectory}' was not found.");
        }
        _options = options ?? new FlorenceGenerationOptions();
        _vision = OnnxModel.Open(
            ResolveGraph(
                modelDirectory,
                "vision_encoder.onnx",
                "vision_encoder_q4.onnx"),
            useDirectML: false);
        try
        {
            _embeddings = OnnxModel.Open(
                ResolveGraph(
                    modelDirectory,
                    "embed_tokens.onnx",
                    "embed_tokens_q4.onnx"),
                useDirectML: false);
            _encoder = OnnxModel.Open(
                ResolveGraph(
                    modelDirectory,
                    "encoder_model.onnx",
                    "encoder_model_q4.onnx"),
                useDirectML: false);
            _decoderInitial = OnnxModel.Open(
                ResolveGraph(
                    modelDirectory,
                    "decoder_model_q4.onnx",
                    "decoder_model.onnx"),
                useDirectML: false);
            _tokenizer = new FlorenceTokenizer(
                Path.Combine(modelDirectory, "tokenizer.json"));
        }
        catch
        {
            _vision.Dispose();
            _embeddings?.Dispose();
            _encoder?.Dispose();
            _decoderInitial?.Dispose();
            throw;
        }
    }

    public FlorenceGenerationResult GenerateCaption(Mat image)
    {
        return Generate(
            image,
            "What does the image describe?");
    }

    public FlorenceGenerationResult GenerateDetailedCaption(Mat image)
    {
        return Generate(
            image,
            "Describe with a paragraph what is shown in the image.");
    }

    public FlorenceGenerationResult GenerateOmniParserIconCaption(Mat crop)
    {
        ArgumentNullException.ThrowIfNull(crop);
        using var icon = new Mat();
        Cv2.Resize(
            crop,
            icon,
            new Size(64, 64),
            0,
            0,
            InterpolationFlags.Linear);
        return Generate(
            icon,
            "What does the image describe?");
    }

    public FlorenceGenerationResult Generate(Mat image, string prompt)
    {
        using var clock = new StopwatchScope();
        using FlorenceImageInput imageInput = FlorenceImageProcessor.Process(image);
        long[] promptIds = _tokenizer.Encode(prompt)
            .Select(id => (long)id)
            .ToArray();
        using var inputIds = TensorFactory.FromArray(promptIds, [1, promptIds.Length]);
        using Tensor textEmbeds = RunSingle(
            _embeddings,
            "input_ids",
            inputIds);
        using Tensor imageFeatures = RunSingle(
            _vision,
            "pixel_values",
            imageInput.PixelValues);
        using Tensor encoderInputs = ConcatenateSequence(
            imageFeatures,
            textEmbeds);
        int encoderLength = checked((int)encoderInputs.Shape[1]);
        using var attentionMask = TensorFactory.FromArray(
            Enumerable.Repeat(1L, encoderLength).ToArray(),
            [1, encoderLength]);
        using Tensor encoderState = RunSingle(
            _encoder,
            new Dictionary<string, Tensor>
            {
                ["attention_mask"] = attentionMask,
                ["inputs_embeds"] = encoderInputs,
            });

        var generated = new List<int>(_options.MaxNewTokens);
        while (generated.Count < _options.MaxNewTokens)
        {
            long[] decoderTokens =
            [
                2,
                .. generated.Select(token => (long)token),
            ];
            using var decoderIds = TensorFactory.FromArray(
                decoderTokens,
                [1, decoderTokens.Length]);
            using Tensor decoderEmbeds = RunSingle(
                _embeddings,
                "input_ids",
                decoderIds);
            IReadOnlyDictionary<string, Tensor> output = _decoderInitial.Run(
                new Dictionary<string, Tensor>
                {
                    ["encoder_attention_mask"] = attentionMask,
                    ["encoder_hidden_states"] = encoderState,
                    ["inputs_embeds"] = decoderEmbeds,
                },
                new OnnxRunOptions(
                    _options.MaximumInputBytes,
                    _options.MaximumOutputBytes));
            try
            {
                Tensor logits = output["logits"];
                if (string.Equals(
                    Environment.GetEnvironmentVariable("POWERTORCH_FLORENCE_TRACE"),
                    "1",
                    StringComparison.Ordinal) &&
                    generated.Count < 4)
                {
                    Console.Error.WriteLine(
                        "florence-step={0} {1}",
                        generated.Count,
                        string.Join(
                            " ",
                            TopTokens(
                                logits.AsSpan<float>(),
                                checked((int)logits.Shape[2]),
                                8)
                                .Select(item => $"{item.Token}:{item.Score:F5}")));
                }
                long currentToken = generated.Count == 0
                    ? 0
                    : ArgMax(
                        logits.AsSpan<float>(),
                        checked((int)logits.Shape[2]),
                        generated,
                        noRepeatNgramSize: 3);
                generated.Add(checked((int)currentToken));
                if (currentToken == 2)
                {
                    break;
                }
            }
            finally
            {
                DisposeAll(output.Values);
            }
        }

        return new FlorenceGenerationResult(
            _tokenizer.Decode(generated),
            prompt,
            generated,
            clock.Elapsed);
    }

    public void Dispose()
    {
        _vision.Dispose();
        _embeddings.Dispose();
        _encoder.Dispose();
        _decoderInitial.Dispose();
        _tokenizer.Dispose();
    }

    private static Tensor RunSingle(
        OnnxModel model,
        string name,
        Tensor input)
    {
        IReadOnlyDictionary<string, Tensor> output = model.Run(
            new Dictionary<string, Tensor>
            {
                [name] = input,
            });
        return TakeSingle(output);
    }

    private static Tensor RunSingle(
        OnnxModel model,
        IReadOnlyDictionary<string, Tensor> inputs)
    {
        IReadOnlyDictionary<string, Tensor> output = model.Run(inputs);
        return TakeSingle(output);
    }

    private static Tensor TakeSingle(IReadOnlyDictionary<string, Tensor> output)
    {
        if (output.Count != 1)
        {
            DisposeAll(output.Values);
            throw new InvalidDataException(
                $"Expected one ONNX output but received {output.Count}.");
        }
        return output.Values.Single();
    }

    private static string ResolveGraph(
        string directory,
        string preferred,
        string fallback)
    {
        string preferredPath = Path.Combine(directory, preferred);
        if (File.Exists(preferredPath))
        {
            return preferredPath;
        }
        string fallbackPath = Path.Combine(directory, fallback);
        if (File.Exists(fallbackPath))
        {
            return fallbackPath;
        }
        throw new FileNotFoundException(
            $"Neither '{preferred}' nor '{fallback}' was found in '{directory}'.");
    }

    private static Tensor ConcatenateSequence(Tensor first, Tensor second)
    {
        if (first.Shape.Count != 3 ||
            second.Shape.Count != 3 ||
            first.Shape[0] != 1 ||
            second.Shape[0] != 1 ||
            first.Shape[2] != second.Shape[2])
        {
            throw new InvalidDataException(
                "Florence image and text embeddings must have compatible [1, sequence, hidden] shapes.");
        }

        int hidden = checked((int)first.Shape[2]);
        int firstLength = checked((int)first.Shape[1]);
        int secondLength = checked((int)second.Shape[1]);
        Tensor output = TensorFactory.Empty(
            DataType.Float32,
            1,
            firstLength + secondLength,
            hidden);
        first.AsSpan<float>().CopyTo(output.AsSpan<float>());
        second.AsSpan<float>().CopyTo(
            output.AsSpan<float>().Slice(checked((int)first.ElementCount)));
        return output;
    }


    private static long ArgMax(
        ReadOnlySpan<float> logits,
        int vocabularySize,
        IReadOnlyList<int> generated,
        int noRepeatNgramSize)
    {
        ReadOnlySpan<float> row = logits.Slice(
            logits.Length - vocabularySize,
            vocabularySize);
        int token = -1;
        float score = float.NegativeInfinity;
        var banned = BannedForNgram(
            generated,
            noRepeatNgramSize);
        for (int current = 0; current < row.Length; current++)
        {
            if (!banned.Contains(current) &&
                row[current] > score)
            {
                token = current;
                score = row[current];
            }
        }
        if (token < 0)
        {
            throw new InvalidDataException("Florence produced no finite, permitted next token.");
        }
        return token;
    }

    private static HashSet<int> BannedForNgram(
        IReadOnlyList<int> generated,
        int ngramSize)
    {
        var banned = new HashSet<int>();
        if (ngramSize <= 1 || generated.Count + 1 < ngramSize)
        {
            return banned;
        }
        int prefixLength = ngramSize - 1;
        int[] prefix = generated
            .Skip(generated.Count - prefixLength)
            .ToArray();
        for (int index = 0; index + ngramSize <= generated.Count; index++)
        {
            if (generated
                .Skip(index)
                .Take(prefixLength)
                .SequenceEqual(prefix))
            {
                banned.Add(generated[index + prefixLength]);
            }
        }
        return banned;
    }

    private static (int Token, float Score)[] TopTokens(
        ReadOnlySpan<float> logits,
        int vocabularySize,
        int count)
    {
        ReadOnlySpan<float> row = logits.Slice(
            logits.Length - vocabularySize,
            vocabularySize);
        var top = new List<(int Token, float Score)>(vocabularySize);
        for (int index = 0; index < row.Length; index++)
        {
            top.Add((index, row[index]));
        }
        return top
            .OrderByDescending(item => item.Score)
            .Take(count)
            .ToArray();
    }

    private static void DisposeAll(IEnumerable<Tensor> tensors)
    {
        foreach (Tensor tensor in tensors.ToArray())
        {
            tensor.Dispose();
        }
    }

    private sealed class StopwatchScope : IDisposable
    {
        private readonly System.Diagnostics.Stopwatch _clock =
            System.Diagnostics.Stopwatch.StartNew();

        public TimeSpan Elapsed => _clock.Elapsed;

        public void Dispose() => _clock.Stop();
    }
}
