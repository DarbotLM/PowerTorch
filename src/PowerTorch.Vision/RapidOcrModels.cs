namespace PowerTorch.Vision;

public sealed record RapidOcrLine(
    string Text,
    double Confidence,
    IReadOnlyList<RapidOcrPoint> Polygon);

public readonly record struct RapidOcrPoint(double X, double Y);

public sealed record RapidOcrResult(
    string Text,
    IReadOnlyList<RapidOcrLine> Lines,
    TimeSpan DetectionElapsed,
    TimeSpan RecognitionElapsed);

public sealed record RapidOcrOptions(
    int DetectorSideLength = 736,
    float DetectionThreshold = 0.3f,
    float BoxThreshold = 0.5f,
    int MaxCandidates = 1000,
    double UnclipRatio = 1.6,
    bool UseOrientationClassifier = true,
    float OrientationThreshold = 0.9f,
    int RecognitionHeight = 48,
    int RecognitionWidth = 320,
    int MinimumTextSide = 3);
