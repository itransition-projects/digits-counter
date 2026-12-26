using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace DigitsOnnxApp.Preprocessing;

public static class ImagePreprocessor
{
    public const int CanvasSize = 28;
    private const int BoxSize = 20;
    private const byte BackgroundThreshold = 20;

    private const float MnistMean = 0.1307f;
    private const float MnistStd = 0.3081f;
    
    public static void LoadAndPreprocess(string imagePath, float[] destination, int offset)
    {
        using var image = Image.Load<L8>(imagePath);

        int width = image.Width;
        int height = image.Height;

        int minX = width, minY = height, maxX = -1, maxY = -1;

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                byte value = image[x, y].PackedValue;
                if (value <= BackgroundThreshold)
                {
                    image[x, y] = new L8(0);
                }
                else
                {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        float[,] canvas = new float[CanvasSize, CanvasSize];

        if (maxX >= minX && maxY >= minY)
        {
            int cropW = maxX - minX + 1;
            int cropH = maxY - minY + 1;

            float scale = BoxSize / (float)Math.Max(cropW, cropH);
            int newW = Math.Max(1, (int)Math.Round(cropW * scale));
            int newH = Math.Max(1, (int)Math.Round(cropH * scale));

            image.Mutate(ctx => ctx
                .Crop(new Rectangle(minX, minY, cropW, cropH))
                .Resize(new ResizeOptions
                {
                    Size = new Size(newW, newH),
                    Mode = ResizeMode.Stretch,
                    Sampler = KnownResamplers.Lanczos3
                }));

            int offX = (CanvasSize - newW) / 2;
            int offY = (CanvasSize - newH) / 2;

            double massSum = 0;
            double cxSum = 0;
            double cySum = 0;

            for (int y = 0; y < newH; y++)
            {
                for (int x = 0; x < newW; x++)
                {
                    float val = image[x, y].PackedValue;
                    int cy = offY + y;
                    int cx = offX + x;
                    canvas[cy, cx] = val;

                    massSum += val;
                    cxSum += cx * val;
                    cySum += cy * val;
                }
            }

            if (massSum > 0)
            {
                double meanX = cxSum / massSum;
                double meanY = cySum / massSum;
                int shiftX = (int)Math.Round((CanvasSize - 1) / 2.0 - meanX);
                int shiftY = (int)Math.Round((CanvasSize - 1) / 2.0 - meanY);

                float[,] shifted = new float[CanvasSize, CanvasSize];
                for (int y = 0; y < CanvasSize; y++)
                {
                    for (int x = 0; x < CanvasSize; x++)
                    {
                        int dstX = x + shiftX;
                        int dstY = y + shiftY;
                        if (dstX >= 0 && dstX < CanvasSize && dstY >= 0 && dstY < CanvasSize)
                        {
                            shifted[dstY, dstX] = canvas[y, x];
                        }
                    }
                }
                canvas = shifted;
            }
        }

        int idx = offset;
        for (int y = 0; y < CanvasSize; y++)
        {
            for (int x = 0; x < CanvasSize; x++)
            {
                float normalized = (canvas[y, x] / 255f - MnistMean) / MnistStd;
                destination[idx++] = normalized;
            }
        }
    }
}