# digits-counter

Консольное приложение на C# (.NET 10) для подсчёта количества рукописных цифр (`0–9`) на изображениях с помощью обученного ансамбля нейросетей в формате ONNX.

## О модели

Для решения задачи был обучен ансамбль из **4 свёрточных нейросетей** на датасете **MNIST** (60 000 train / 10 000 test) на PyTorch:

- **2 × `DigitCNN`** (VGG-style: `Conv2d → BatchNorm → ReLU → MaxPool → Dropout2d`)
- **2 × `DigitResNet`** (ResNet-style с residual-блоками и `SiLU`)

При обучении применялись аугментации (`RandomAffine`: повороты, масштаб, сдвиги, shear; мягкий `GaussianBlur`) и `label smoothing`. Все 4 модели объединены в единый ONNX-граф (`models/digits_ensemble.onnx`, 9.8 МБ), усредняющий вероятности `softmax`.

- **Точность ансамбля на MNIST test:** `99.73%`
- **Вход:** `input` — `float32[batch_size, 1, 28, 28]` (нормализация `mean = 0.1307`, `std = 0.3081`)
- **Выход:** `probabilities` — `float32[batch_size, 10]`
