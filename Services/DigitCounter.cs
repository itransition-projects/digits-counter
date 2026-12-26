using System.Diagnostics;
using DigitsOnnxApp.Inference;
using DigitsOnnxApp.Preprocessing;

namespace DigitsOnnxApp.Services;

public sealed record CountSummary(
    int TotalFiles,
    int[] Counts,
    double MeanConfidence,
    int LowConfidenceCount,
    TimeSpan Elapsed
);

public sealed class DigitCounter(DigitClassifier classifier, int batchSize = 256)
{
    public CountSummary CountDirectory(string imagesDir)
    {
        if (!Directory.Exists(imagesDir))
            throw new DirectoryNotFoundException($"Images directory not found: {imagesDir}");

        string[] files = Directory
            .EnumerateFiles(imagesDir, "*.jpg", SearchOption.AllDirectories)
            .Where(path => !path.Contains("__MACOSX", StringComparison.OrdinalIgnoreCase))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (files.Length == 0)
            throw new InvalidOperationException($"No JPG files found in {imagesDir}");

        int imageFloats = ImagePreprocessor.CanvasSize * ImagePreprocessor.CanvasSize;
        float[] buffer = new float[batchSize * imageFloats];
        int[] counts = new int[10];

        double confidenceSum = 0;
        int lowConfidenceCount = 0;
        var sw = Stopwatch.StartNew();

        for (int start = 0; start < files.Length; start += batchSize)
        {
            int currentBatch = Math.Min(batchSize, files.Length - start);

            for (int i = 0; i < currentBatch; i++)
            {
                ImagePreprocessor.LoadAndPreprocess(files[start + i], buffer, i * imageFloats);
            }

            Prediction[] predictions = classifier.PredictBatch(buffer, currentBatch);
            foreach (Prediction p in predictions)
            {
                counts[p.Digit]++;
                confidenceSum += p.Confidence;
                if (p.Confidence < 0.70f)
                    lowConfidenceCount++;
            }
        }

        sw.Stop();
        return new CountSummary(
            TotalFiles: files.Length,
            Counts: counts,
            MeanConfidence: confidenceSum / files.Length,
            LowConfidenceCount: lowConfidenceCount,
            Elapsed: sw.Elapsed
        );
    }
}