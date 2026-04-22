# SteganoGAN на COCO val2017

Полноценный дипломный проект на `PyTorch` для текстовой стеганографии по схеме `encoder + decoder + discriminator`.

Идея проекта:

- `Encoder` получает обычное RGB-изображение и бинарное представление текста, после чего генерирует малое остаточное возмущение и создает `stego image`.
- `Decoder` принимает `stego image` и восстанавливает встроенное сообщение.
- `Discriminator` пытается отличить обычные изображения COCO от контейнеров после встраивания.
- Обучение идет как смесь `adversarial loss`, `reconstruction loss` и `message reconstruction loss`.

## Архитектура

### 1. Encoder

- На вход подаются:
  - изображение `B x 3 x H x W`
  - битовый вектор сообщения `B x L`
- Сообщение разворачивается в пространственную карту `B x L x H x W`.
- Энкодер смешивает признаки изображения и сообщения и генерирует ограниченный residual.
- Итоговая формула:

```text
stego = clamp(cover + residual, 0, 1)
```

### 2. Decoder

- Сверточная сеть получает `stego image`.
- На выходе формирует логиты для каждого бита встроенного текста.
- Длина текста кодируется отдельным префиксом, поэтому модель умеет восстанавливать строку обратно в `UTF-8`.

### 3. Discriminator

- Patch-style дискриминатор на сверточных блоках со spectral normalization.
- Максимизирует различимость `cover` и `stego`.

## Структура проекта

```text
.
├── configs/default.yaml
├── download_coco_val2017.py
├── evaluate.py
├── infer.py
├── train.py
└── steganogan/
    ├── config.py
    ├── factory.py
    ├── data/coco.py
    ├── models/
    ├── training/
    └── utils/
```

## Подготовка среды

Рекомендуемая версия Python: `3.10 - 3.12`.

Это важно, потому что на Windows `PyTorch` обычно ставится именно под эти версии, а не под `Python 3.14`.

Установка:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Загрузка COCO val2017

```bash
python download_coco_val2017.py --output-dir ./data/coco
```

После этого ожидается структура:

```text
data/coco/
├── val2017/
└── annotations/
    └── captions_val2017.json
```

## Конфиг

Главные параметры лежат в [configs/default.yaml](C:/Users/Danil/Documents/Codex/2026-04-22-gan-coco-val-2017-steganogan-pytorch/configs/default.yaml):

- `dataset.images_dir` - путь к `val2017`
- `dataset.captions_path` - аннотации COCO captions
- `dataset.message_source`:
  - `captions` - скрываем реальные подписи COCO
  - `random_ascii` - скрываем случайный текст
  - `mixed` - смешанный режим
- `dataset.max_message_bytes` - максимальный размер секрета
- `training.lambda_adv`, `lambda_recon`, `lambda_message` - веса потерь

## Обучение

```bash
python train.py --config configs/default.yaml
```

Артефакты появятся в директории `runs/steganogan_coco_val2017/`:

- `checkpoints/latest.pth`
- `checkpoints/best_message.pth`
- `samples/*.png`
- `reports/history.jsonl`
- `resolved_config.yaml`

## Оценка модели

```bash
python evaluate.py --checkpoint runs/steganogan_coco_val2017/checkpoints/best_message.pth
```

Метрики:

- `bit_accuracy`
- `message_accuracy`
- `psnr`
- `ssim`

## Инференс

### Встраивание текста

```bash
python infer.py embed ^
  --checkpoint runs/steganogan_coco_val2017/checkpoints/best_message.pth ^
  --cover ./example.jpg ^
  --text "Secret message for thesis demo" ^
  --output ./example_stego.png
```

### Извлечение текста

```bash
python infer.py extract ^
  --checkpoint runs/steganogan_coco_val2017/checkpoints/best_message.pth ^
  --stego ./example_stego.png
```

## Формула оптимизации

Генераторная часть (`encoder + decoder`) минимизирует:

```text
L_G = λ_adv * L_adv + λ_recon * L_l1 + λ_msg * L_bce
```

где:

- `L_adv` - заставляет `stego` выглядеть как обычное изображение,
- `L_l1` - ограничивает искажение контейнера,
- `L_bce` - учит корректно восстанавливать скрытое сообщение.

Дискриминатор минимизирует обычную бинарную adversarial loss.

## Что можно добавить в дипломе

- сравнение `captions` vs `random_ascii` как скрываемых сообщений;
- ablation study по длине сообщения;
- сравнение веса `lambda_adv`;
- ROC / accuracy для извлечения текста;
- сравнение визуального качества по `PSNR` и `SSIM`;
- сравнение с классическими LSB-подходами.

## Ограничения текущей версии

- Проект рассчитан именно на `COCO val2017`, который маленький для GAN-обучения, поэтому для лучшего качества можно позже перейти и на `train2017`.
- Это дипломная baseline-реализация в духе `SteganoGAN`, а не точная реплика конкретной статьи.
- Для полноценного запуска нужен установленный `torch` и совместимая версия Python.

