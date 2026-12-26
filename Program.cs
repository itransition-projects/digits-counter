using DigitsOnnxApp.Inference;
using DigitsOnnxApp.Services;

string imagesDir = args.Length > 0
    ? args[0]
    : Path.Combine("data", "digits");

string modelPath = args.Length > 1
    ? args[1]
    : Path.Combine("models", "digits_ensemble.onnx");

using var classifier = new DigitClassifier(modelPath);
var counter = new DigitCounter(classifier, batchSize: 256);

CountSummary summary = counter.CountDirectory(imagesDir);
Console.WriteLine($"[{string.Join(", ", summary.Counts)}]");