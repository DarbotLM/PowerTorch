using System.Diagnostics;
using System.Text.Json;
using Clipper2Lib;
using OpenCvSharp;
using PowerTorch.Core;
using PowerTorch.Serialization;

namespace PowerTorch.Vision;

public sealed class RapidOcrEngine : IDisposable
{
    private readonly OnnxModel _detector;
    private readonly OnnxModel _recognizer;
    private readonly OnnxModel? _classifier;
    private readonly string[] _characters;
    private readonly RapidOcrOptions _options;

    public RapidOcrEngine(
        string detectorModelPath,
        string recognizerModelPath,
        string? classifierModelPath = null,
        RapidOcrOptions? options = null)
    {
        _options = options ?? new RapidOcrOptions();
        if (_options.DetectorSideLength <= 0 ||
            _options.RecognitionHeight <= 0 ||
            _options.RecognitionWidth <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                "Detector and recognizer dimensions must be positive.");
        }

        _detector = OnnxModel.Open(detectorModelPath, useDirectML: false);
        try
        {
            _recognizer = OnnxModel.Open(recognizerModelPath, useDirectML: false);
            _classifier = classifierModelPath is null
                ? null
                : OnnxModel.Open(classifierModelPath, useDirectML: false);
            _characters = ReadCharacters(_recognizer.Metadata);
        }
        catch
        {
            _detector.Dispose();
            _recognizer?.Dispose();
            _classifier?.Dispose();
            throw;
        }
    }

    public RapidOcrResult RecognizeFile(string path)
    {
        using var image = Cv2.ImRead(path, ImreadModes.Color);
        if (image.Empty())
        {
            throw new InvalidDataException($"Image '{path}' could not be decoded.");
        }
        return Recognize(image);
    }

    public RapidOcrResult RecognizeBytes(ReadOnlySpan<byte> bytes)
    {
        using var image = Cv2.ImDecode(bytes.ToArray(), ImreadModes.Color);
        if (image.Empty())
        {
            throw new InvalidDataException("The image bytes could not be decoded.");
        }
        return Recognize(image);
    }

    public RapidOcrResult Recognize(Mat source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var overall = Stopwatch.StartNew();
        var detection = Stopwatch.StartNew();
        DetectedRegion[] regions = Detect(source);
        detection.Stop();

        var lines = new List<RapidOcrLine>(regions.Length);
        var recognition = Stopwatch.StartNew();
        foreach (DetectedRegion region in regions)
        {
            using Mat crop = CropRegion(source, region.Points);
            Mat oriented = crop;
            bool ownsOriented = false;
            try
            {
                if (_options.UseOrientationClassifier && _classifier is not null)
                {
                    oriented = Orient(crop);
                    ownsOriented = !ReferenceEquals(oriented, crop);
                }
                (string text, double score) = RecognizeCrop(oriented);
                lines.Add(new RapidOcrLine(
                    text,
                    score,
                    region.Points
                        .Select(point => new RapidOcrPoint(point.X, point.Y))
                        .ToArray()));
            }
            finally
            {
                if (ownsOriented)
                {
                    oriented.Dispose();
                }
            }
        }
        recognition.Stop();
        overall.Stop();

        return new RapidOcrResult(
            string.Join(
                Environment.NewLine,
                lines.Where(line => line.Text.Length > 0).Select(line => line.Text)),
            lines,
            detection.Elapsed,
            recognition.Elapsed);
    }

    public void Dispose()
    {
        _detector.Dispose();
        _recognizer.Dispose();
        _classifier?.Dispose();
    }

    private DetectedRegion[] Detect(Mat source)
    {
        (int width, int height) = ResizeDimensions(
            source.Width,
            source.Height,
            _options.DetectorSideLength);
        using var resized = new Mat();
        Cv2.Resize(source, resized, new Size(width, height));
        using var input = TensorFactory.FromArray(
            BgrChwNormalized(resized),
            [1, 3, height, width]);
        IReadOnlyDictionary<string, Tensor> outputs = _detector.Run(
            new Dictionary<string, Tensor>
            {
                [_detector.Metadata.Inputs[0].Name] = input,
            });
        try
        {
            Tensor output = outputs.Values.Single();
            float[] prediction = output.AsSpan<float>().ToArray();
            long[] dimensions = output.Shape.ToArray();
            if (dimensions.Length != 4 ||
                dimensions[0] != 1 ||
                dimensions[1] != 1 ||
                dimensions[2] != height ||
                dimensions[3] != width)
            {
                throw new InvalidDataException(
                    $"Detector output shape [{string.Join(',', dimensions)}] does not match input {height}x{width}.");
            }

            using var mask = new Mat(height, width, MatType.CV_8UC1, Scalar.Black);
            for (int index = 0; index < width * height; index++)
            {
                mask.Set(
                    index / width,
                    index % width,
                    prediction[index] > _options.DetectionThreshold
                        ? (byte)255
                        : (byte)0);
            }

            using var kernel = Cv2.GetStructuringElement(
                MorphShapes.Rect,
                new Size(2, 2));
            Cv2.Dilate(mask, mask, kernel);
            Cv2.FindContours(
                mask,
                out Point[][] contours,
                out _,
                RetrievalModes.List,
                ContourApproximationModes.ApproxSimple);

            var regions = new List<DetectedRegion>(
                Math.Min(contours.Length, _options.MaxCandidates));
            foreach (Point[] contour in contours
                .OrderByDescending(points => Cv2.ContourArea(points))
                .Take(_options.MaxCandidates))
            {
                RotatedRect rotated = Cv2.MinAreaRect(contour);
                Point2f[] points = Cv2.BoxPoints(rotated);
                if (Math.Min(rotated.Size.Width, rotated.Size.Height) < 3)
                {
                    continue;
                }
                double score = PolygonMean(
                    prediction,
                    width,
                    height,
                    points);
                if (score < _options.BoxThreshold)
                {
                    continue;
                }
                Point2f[] expanded = Unclip(
                    points,
                    _options.UnclipRatio);
                RotatedRect expandedRect = Cv2.MinAreaRect(expanded);
                Point2f[] expandedPoints = OrderClockwise(Cv2.BoxPoints(expandedRect));
                ScaleToSource(expandedPoints, width, height, source.Width, source.Height);
                if (Distance(expandedPoints[0], expandedPoints[1]) <=
                        _options.MinimumTextSide ||
                    Distance(expandedPoints[0], expandedPoints[3]) <=
                        _options.MinimumTextSide)
                {
                    continue;
                }
                regions.Add(new DetectedRegion(expandedPoints, score));
            }
            return regions
                .OrderBy(region => region.Points.Min(point => point.Y))
                .ThenBy(region => region.Points.Min(point => point.X))
                .ToArray();
        }
        finally
        {
            foreach (Tensor tensor in outputs.Values)
            {
                tensor.Dispose();
            }
        }
    }

    private Mat Orient(Mat crop)
    {
        using var normalized = new Mat();
        int resizedWidth = Math.Min(
            192,
            Math.Max(1, checked((int)Math.Ceiling(crop.Width / (double)crop.Height * 48))));
        Cv2.Resize(crop, normalized, new Size(resizedWidth, 48));
        float[] data = new float[3 * 48 * 192];
        CopyPaddedChw(normalized, data, 48, 192);
        using var input = TensorFactory.FromArray(data, [1, 3, 48, 192]);
        IReadOnlyDictionary<string, Tensor> outputs = _classifier!.Run(
            new Dictionary<string, Tensor>
            {
                [_classifier.Metadata.Inputs[0].Name] = input,
            });
        try
        {
            float[] probabilities = outputs.Values.Single().AsSpan<float>().ToArray();
            int index = ArgMax(probabilities);
            if (index == 1 && probabilities[index] > _options.OrientationThreshold)
            {
                var rotated = new Mat();
                Cv2.Rotate(crop, rotated, RotateFlags.Rotate180);
                return rotated;
            }
            return crop;
        }
        finally
        {
            foreach (Tensor tensor in outputs.Values)
            {
                tensor.Dispose();
            }
        }
    }

    private (string Text, double Confidence) RecognizeCrop(Mat crop)
    {
        double ratio = crop.Width / (double)crop.Height;
        int targetWidth = checked((int)Math.Ceiling(
            _options.RecognitionHeight * ratio));
        targetWidth = Math.Max(1, targetWidth);
        int paddedWidth = checked((int)Math.Ceiling(
            _options.RecognitionHeight *
            Math.Max(
                _options.RecognitionWidth / (double)_options.RecognitionHeight,
                ratio)));
        using var resized = new Mat();
        Cv2.Resize(crop, resized, new Size(targetWidth, _options.RecognitionHeight));
        float[] inputData = new float[3 * _options.RecognitionHeight * paddedWidth];
        CopyPaddedChw(resized, inputData, _options.RecognitionHeight, paddedWidth);
        using var input = TensorFactory.FromArray(
            inputData,
            [1, 3, _options.RecognitionHeight, paddedWidth]);
        IReadOnlyDictionary<string, Tensor> outputs = _recognizer.Run(
            new Dictionary<string, Tensor>
            {
                [_recognizer.Metadata.Inputs[0].Name] = input,
            });
        try
        {
            Tensor output = outputs.Values.Single();
            long[] shape = output.Shape.ToArray();
            if (shape.Length != 3 ||
                shape[0] != 1 ||
                shape[2] != _characters.Length)
            {
                throw new InvalidDataException(
                    $"Recognizer shape [{string.Join(',', shape)}] does not match {_characters.Length} characters.");
            }
            return DecodeCtc(output.AsSpan<float>(), checked((int)shape[1]));
        }
        finally
        {
            foreach (Tensor tensor in outputs.Values)
            {
                tensor.Dispose();
            }
        }
    }

    private (string Text, double Confidence) DecodeCtc(
        ReadOnlySpan<float> logits,
        int sequenceLength)
    {
        var text = new List<string>(sequenceLength);
        var confidences = new List<double>(sequenceLength);
        int previous = -1;
        for (int time = 0; time < sequenceLength; time++)
        {
            int token = 0;
            float probability = float.NegativeInfinity;
            ReadOnlySpan<float> row = logits.Slice(
                time * _characters.Length,
                _characters.Length);
            for (int character = 0; character < row.Length; character++)
            {
                if (row[character] > probability)
                {
                    token = character;
                    probability = row[character];
                }
            }
            if (token != 0 && token != previous)
            {
                text.Add(_characters[token]);
                confidences.Add(probability);
            }
            previous = token;
        }
        return (
            string.Concat(text),
            confidences.Count == 0 ? 0 : confidences.Average());
    }

    private static string[] ReadCharacters(OnnxModelInfo metadata)
    {
        if (!metadata.CustomMetadata.TryGetValue("character", out string? raw) ||
            string.IsNullOrWhiteSpace(raw))
        {
            throw new InvalidDataException(
                "The recognizer ONNX model does not expose its character metadata.");
        }
        string[]? characters;
        if (raw.TrimStart().StartsWith('['))
        {
            characters = JsonSerializer.Deserialize<string[]>(raw);
        }
        else
        {
            characters = raw
                .Split('\n', StringSplitOptions.None)
                .Select(character => character.TrimEnd('\r'))
                .Where(character => character.Length > 0)
                .ToArray();
        }
        if (characters is null || characters.Length == 0)
        {
            throw new InvalidDataException(
                "The recognizer ONNX character metadata is invalid.");
        }
        var result = new List<string>(characters.Length + 2)
        {
            "blank",
        };
        result.AddRange(characters);
        result.Add(" ");
        return result.ToArray();
    }

    private static Mat CropRegion(Mat source, Point2f[] points)
    {
        int width = checked((int)Math.Round(Math.Max(
            Distance(points[0], points[1]),
            Distance(points[2], points[3]))));
        int height = checked((int)Math.Round(Math.Max(
            Distance(points[0], points[3]),
            Distance(points[1], points[2]))));
        width = Math.Max(1, width);
        height = Math.Max(1, height);
        Point2f[] destination =
        [
            new(0, 0),
            new(width, 0),
            new(width, height),
            new(0, height),
        ];
        using Mat transform = Cv2.GetPerspectiveTransform(points, destination);
        var crop = new Mat();
        Cv2.WarpPerspective(
            source,
            crop,
            transform,
            new Size(width, height),
            InterpolationFlags.Cubic,
            BorderTypes.Replicate);
        if (crop.Height / (double)crop.Width >= 1.5)
        {
            var rotated = new Mat();
            Cv2.Rotate(crop, rotated, RotateFlags.Rotate90Clockwise);
            crop.Dispose();
            return rotated;
        }
        return crop;
    }

    private static Point2f[] Unclip(Point2f[] box, double ratio)
    {
        double area = PolygonArea(box);
        double perimeter = box.Zip(
            box.Skip(1).Append(box[0]),
            Distance).Sum();
        if (perimeter <= 0)
        {
            return box;
        }
        double delta = area * ratio / perimeter;
        var input = new PathD(box.Select(point => new PointD(point.X, point.Y)));
        var result = Clipper.InflatePaths(
            [input],
            delta,
            JoinType.Round,
            EndType.Polygon);
        if (result.Count == 0)
        {
            return box;
        }
        return result[0]
            .Select(point => new Point2f((float)point.x, (float)point.y))
            .ToArray();
    }

    private static double PolygonMean(
        float[] prediction,
        int width,
        int height,
        Point2f[] polygon)
    {
        int minX = Math.Clamp((int)Math.Floor(polygon.Min(point => point.X)), 0, width - 1);
        int maxX = Math.Clamp((int)Math.Ceiling(polygon.Max(point => point.X)), 0, width - 1);
        int minY = Math.Clamp((int)Math.Floor(polygon.Min(point => point.Y)), 0, height - 1);
        int maxY = Math.Clamp((int)Math.Ceiling(polygon.Max(point => point.Y)), 0, height - 1);
        double sum = 0;
        int count = 0;
        for (int y = minY; y <= maxY; y++)
        {
            for (int x = minX; x <= maxX; x++)
            {
                if (PointInPolygon(x, y, polygon))
                {
                    sum += prediction[y * width + x];
                    count++;
                }
            }
        }
        return count == 0 ? 0 : sum / count;
    }

    private static bool PointInPolygon(int x, int y, Point2f[] polygon)
    {
        bool inside = false;
        for (int current = 0, previous = polygon.Length - 1;
            current < polygon.Length;
            previous = current++)
        {
            Point2f a = polygon[current];
            Point2f b = polygon[previous];
            if (((a.Y > y) != (b.Y > y)) &&
                x < (b.X - a.X) * (y - a.Y) / (b.Y - a.Y) + a.X)
            {
                inside = !inside;
            }
        }
        return inside;
    }

    private static Point2f[] OrderClockwise(Point2f[] points)
    {
        Point2f[] byX = points.OrderBy(point => point.X).ToArray();
        Point2f[] left = byX[..2].OrderBy(point => point.Y).ToArray();
        Point2f[] right = byX[2..].OrderBy(point => point.Y).ToArray();
        return [left[0], right[0], right[1], left[1]];
    }

    private static void ScaleToSource(
        Point2f[] points,
        int modelWidth,
        int modelHeight,
        int sourceWidth,
        int sourceHeight)
    {
        for (int index = 0; index < points.Length; index++)
        {
            points[index].X = Math.Clamp(
                points[index].X / modelWidth * sourceWidth,
                0,
                sourceWidth - 1);
            points[index].Y = Math.Clamp(
                points[index].Y / modelHeight * sourceHeight,
                0,
                sourceHeight - 1);
        }
    }

    private static float[] BgrChwNormalized(Mat image)
    {
        int width = image.Width;
        int height = image.Height;
        var result = new float[width * height * 3];
        int offset = width * height;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                Vec3b pixel = image.At<Vec3b>(y, x);
                int position = y * width + x;
                result[position] = ((pixel.Item0 / 255f) - 0.5f) / 0.5f;
                result[offset + position] = ((pixel.Item1 / 255f) - 0.5f) / 0.5f;
                result[(offset * 2) + position] = ((pixel.Item2 / 255f) - 0.5f) / 0.5f;
            }
        }
        return result;
    }

    private static void CopyPaddedChw(
        Mat image,
        float[] destination,
        int height,
        int width)
    {
        int plane = height * width;
        int imageHeight = image.Height;
        int imageWidth = image.Width;
        for (int y = 0; y < imageHeight; y++)
        {
            for (int x = 0; x < imageWidth; x++)
            {
                Vec3b pixel = image.At<Vec3b>(y, x);
                int position = y * width + x;
                destination[position] = ((pixel.Item0 / 255f) - 0.5f) / 0.5f;
                destination[plane + position] = ((pixel.Item1 / 255f) - 0.5f) / 0.5f;
                destination[(plane * 2) + position] = ((pixel.Item2 / 255f) - 0.5f) / 0.5f;
            }
        }
    }

    private static (int Width, int Height) ResizeDimensions(
        int width,
        int height,
        int minimumSide)
    {
        double ratio = Math.Max(1d, minimumSide / (double)Math.Min(width, height));
        int resizedWidth = checked((int)Math.Round(width * ratio));
        int resizedHeight = checked((int)Math.Round(height * ratio));
        return (
            Math.Max(32, checked((int)Math.Round(resizedWidth / 32d) * 32)),
            Math.Max(32, checked((int)Math.Round(resizedHeight / 32d) * 32)));
    }

    private static int ArgMax(float[] values)
    {
        int index = 0;
        for (int current = 1; current < values.Length; current++)
        {
            if (values[current] > values[index])
            {
                index = current;
            }
        }
        return index;
    }

    private static double PolygonArea(Point2f[] points)
    {
        double area = 0;
        for (int index = 0; index < points.Length; index++)
        {
            Point2f next = points[(index + 1) % points.Length];
            area += (points[index].X * next.Y) - (next.X * points[index].Y);
        }
        return Math.Abs(area) / 2;
    }

    private static double Distance(Point2f first, Point2f second) =>
        Math.Sqrt(
            ((first.X - second.X) * (first.X - second.X)) +
            ((first.Y - second.Y) * (first.Y - second.Y)));

    private sealed record DetectedRegion(Point2f[] Points, double Score);
}
