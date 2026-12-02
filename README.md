# SQL-Guard: Highload MySQL/Vitess Router с ML-оценкой запросов (Pure Rust `tract-onnx`)

Проект объединяет **Vitess**, **Rust (Tokio + SQLx + `tract-onnx` + `moka`)** и **ONNX** для защиты высоконагруженного кластера от тяжелых запросов без зависимости от AVX2 и внешних C++ библиотек (`libonnxruntime.so`).

## 1. Генерация ONNX-модели (чистый граф MatMul + Relu)

```bash
cd ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 train_and_export.py
cd ..
```

Скрипт создаст файл `models/query_cost.onnx` со стандартными нейросетевыми операторами ONNX (`MatMul`, `Add`, `Relu`), который на 100% поддерживается движком `tract-onnx`.

## 2. Сборка и запуск Rust-сервиса (без AVX2 и .so)

```bash
cargo run --release
```

При повторном запуске `python3 ml/train_and_export.py` во время работы Rust-сервиса сработает **Hot Reload** через `notify` + `ArcSwap`, и модель обновится в памяти без перезапуска процесса.
