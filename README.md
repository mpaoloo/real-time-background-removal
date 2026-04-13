# Real-Time Background Removal

Приложение для удаления фона в реальном времени с веб‑камеры с использованием сегментации. Поддерживает замену фона на сплошной цвет или размытие фона.

## Выбранное решение

**MediaPipe Selfie Segmentation**  
Модель: `selfie_segmenter.tflite` (TensorFlow Lite)  
Официальный репозиторий: [Google AI Edge MediaPipe Samples](https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/image_segmentation/python/image_segmentation.ipynb)

## Описание архитектуры

- **Тип модели:** свёрточная нейронная сеть (CNN) на базе облегчённой архитектуры **MobileNetV3** с декодером для попиксельной сегментации.
- **Особенности:**
  - Оптимизирована для выполнения на CPU
  - Выдаёт бинарную маску (человек / фон) с высокой скоростью
- **Вход:** RGB‑изображение произвольного размера
- **Выход:** маска вероятностей или категориальная маска (0 – фон, 1 – человек).

## Запуск

### Требования
- Python 3.9+
- Веб‑камера

### Инструкция

1. Клонируйте репозиторий:
   ```bash
   git clone git@github.com:mpaoloo/real-time-background-removal.git
   cd real-time-background-removal

2. Создайте и активируйте виртуальное окружение:
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # Linux / macOS
   venv\Scripts\activate           # Windows

3. Установите зависимости:
   ```bash
   pip install -r requirements.txt

4. Запустите приложение:
    ```bash
    python main.py

### Управление
- `q` – выход из приложения.
- `b` – переключение режима фона (сплошной цвет - размытие фона).

## Результаты

- **Разрешение входного видео:** 640×480 пикселей
- **Средний FPS:** ~13–15 FPS (на процессоре Apple M1, macOS)
- **Устройство:** Apple M1 (CPU, 8 ядер)
- **Качество сегментации:** стабильное, границы чёткие, минимальное мерцание.

Замер FPS выполняется усреднением по 10 последним кадрам, включая инференс модели, постобработку маски и композитинг.

## Демо

[Ссылка на видео с демонстрацией работы](https://drive.google.com/file/d/1RmNmnF7AjNm23naMq6_MS_ARYhIx6wsq/view?usp=sharing)