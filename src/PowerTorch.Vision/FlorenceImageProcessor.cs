using OpenCvSharp;
using PowerTorch.Core;

namespace PowerTorch.Vision;

public sealed record FlorenceImageInput(Tensor PixelValues, int Width, int Height)
    : IDisposable
{
    public void Dispose() => PixelValues.Dispose();
}

public static class FlorenceImageProcessor
{
    public const int Height = 768;
    public const int Width = 768;

    private static readonly float[] Means = [0.485f, 0.456f, 0.406f];
    private static readonly float[] StandardDeviations = [0.229f, 0.224f, 0.225f];

    public static FlorenceImageInput Process(Mat source)
    {
        ArgumentNullException.ThrowIfNull(source);
        using var rgb = new Mat();
        Cv2.CvtColor(source, rgb, ColorConversionCodes.BGR2RGB);
        using var resized = new Mat();
        Cv2.Resize(
            rgb,
            resized,
            new Size(Width, Height),
            0,
            0,
            InterpolationFlags.Cubic);
        float[] values = new float[3 * Width * Height];
        int plane = Width * Height;
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                Vec3b pixel = resized.At<Vec3b>(y, x);
                int index = y * Width + x;
                values[index] = Normalize(pixel.Item0, 0);
                values[plane + index] = Normalize(pixel.Item1, 1);
                values[(plane * 2) + index] = Normalize(pixel.Item2, 2);
            }
        }
        return new FlorenceImageInput(
            TensorFactory.FromArray(values, [1, 3, Height, Width]),
            source.Width,
            source.Height);
    }

    private static float Normalize(byte value, int channel) =>
        ((value / 255f) - Means[channel]) / StandardDeviations[channel];
}
