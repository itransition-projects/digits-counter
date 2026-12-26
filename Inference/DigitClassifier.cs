using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using DigitsOnnxApp.Preprocessing;

namespace DigitsOnnxApp.Inference;

public readonly record struct Prediction(int Digit, float Confidence);

public sealed class DigitClassifier : IDisposable
{
    private const string InputName = "input";
    private const string OutputName = "probabilities";
    private const int NumClasses = 10;

    private readonly InferenceSession _session;

    public DigitClassifier(string modelPath)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);

        _session = new InferenceSession(modelPath);
    }
    
    public Prediction[] PredictBatch(float[] buffer, int batchSize)
    {
        int size = ImagePreprocessor.CanvasSize;
        var inputTensor = new DenseTensor<float>(
            buffer.AsMemory(0, batchSize * size * size),
            new[] { batchSize, 1, size, size }
        );

        var inputs = new List<NamedOnnxValue>(1)
        {
            NamedOnnxValue.CreateFromTensor(InputName, inputTensor)
        };

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        Tensor<float> probs = results.First(r => r.Name == OutputName).AsTensor<float>();

        var predictions = new Prediction[batchSize];
        for (int i = 0; i < batchSize; i++)
        {
            int bestDigit = 0;
            float bestProb = probs[i, 0];
            for (int d = 1; d < NumClasses; d++)
            {
                float p = probs[i, d];
                if (p > bestProb)
                {
                    bestProb = p;
                    bestDigit = d;
                }
            }
            predictions[i] = new Prediction(bestDigit, bestProb);
        }

        return predictions;
    }

    public void Dispose() => _session.Dispose();
}