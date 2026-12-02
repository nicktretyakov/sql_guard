import os
import re
import numpy as np
import pandas as pd
import mysql.connector
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

# Регулярные выражения, идентичные Rust-модулю (src/estimator.rs)
RE_STR = re.compile(r"'[^']*'")
RE_NUM = re.compile(r"\b\d+\b")

def normalize_sql(sql: str) -> str:
    no_strings = RE_STR.sub("?", sql)
    return RE_NUM.sub("?", no_strings).lower()

def extract_features(norm_sql: str) -> list[float]:
    return [
        float(len(norm_sql)),
        float(norm_sql.count("join")),
        float(norm_sql.count("select")),
        float(norm_sql.count("group by")),
        float(norm_sql.count("order by")),
        1.0 if "like '%" in norm_sql else 0.0,
        1.0 if "limit" in norm_sql else 0.0,
        float(norm_sql.count("or ")),
    ]

def fetch_mysql_metrics() -> pd.DataFrame:
    conn = mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "readonly_metrics"),
        password=os.getenv("MYSQL_PASSWORD", "password"),
        database="performance_schema"
    )
    query = """
        SELECT 
            DIGEST_TEXT AS sql_text,
            (AVG_TIMER_WAIT / 1000000000) AS avg_ms
        FROM events_statements_summary_by_digest
        WHERE DIGEST_TEXT IS NOT NULL
          AND COUNT_STAR > 5
          AND (DIGEST_TEXT LIKE 'SELECT%' OR DIGEST_TEXT LIKE 'UPDATE%' OR DIGEST_TEXT LIKE 'DELETE%')
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df

def generate_synthetic_fallback() -> pd.DataFrame:
    samples = [
        ("SELECT id, email FROM users WHERE status = 'active' LIMIT 50", 4.5),
        ("SELECT * FROM orders JOIN users ON orders.user_id = users.id WHERE total > 100", 85.0),
        ("SELECT u.name, COUNT(o.id) FROM users u JOIN orders o ON u.id = o.user_id GROUP BY u.name ORDER BY COUNT(o.id)", 420.0),
        ("SELECT * FROM logs WHERE message LIKE '%error%' OR message LIKE '%timeout%'", 3200.0),
        ("SELECT * FROM transactions t1 JOIN transactions t2 ON t1.parent_id = t2.id JOIN users u ON t1.user_id = u.id GROUP BY u.country", 6800.0),
    ] * 250

    rng = np.random.default_rng(42)
    noisy_samples = [
        (sql, max(1.0, ms * rng.uniform(0.90, 1.10))) for sql, ms in samples
    ]
    return pd.DataFrame(noisy_samples, columns=["sql_text", "avg_ms"])

def train_mlp_numpy(X: np.ndarray, y: np.ndarray, hidden_dim: int = 32, epochs: int = 1500, lr: float = 0.005):
    """Обучение компактного 2-слойного MLP (стандартные ONNX операторы Gemm + Relu, 100% совместимость с tract-onnx)"""
    rng = np.random.default_rng(42)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X_norm = (X - mean) / std

    y_col = y.reshape(-1, 1)
    in_dim = X.shape[1]

    W1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros((1, hidden_dim), dtype=np.float32)
    W2 = (rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros((1, 1), dtype=np.float32)

    # Adam optimizer
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    for step in range(1, epochs + 1):
        z1 = X_norm @ W1 + b1
        a1 = np.maximum(0.0, z1)
        pred = a1 @ W2 + b2

        diff = (pred - y_col) * (2.0 / len(X_norm))
        dW2 = a1.T @ diff
        db2 = diff.sum(axis=0, keepdims=True)
        da1 = diff @ W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X_norm.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        grads = [dW1, db1, dW2, db2]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * (g * g)
            m_hat = m[i] / (1.0 - 0.9 ** step)
            v_hat = v[i] / (1.0 - 0.999 ** step)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Встраиваем нормализацию (X - mean) / std прямо в первый линейный слой W1_fused, b1_fused
    W1_fused = (W1 / std.T).astype(np.float32)
    b1_fused = (b1 - (mean / std) @ W1).astype(np.float32)
    return W1_fused, b1_fused.flatten(), W2.astype(np.float32), b2.flatten().astype(np.float32)

def export_pure_onnx(W1, b1, W2, b2, output_path: str):
    """Экспорт в чистый ONNX граф (Sub/Mul/MatMul/Add/Relu) без ai.onnx.ml расширений"""
    X_info = helper.make_tensor_value_info("float_input", TensorProto.FLOAT, [1, 8])
    Y_info = helper.make_tensor_value_info("predicted_ms", TensorProto.FLOAT, [1, 1])

    initializers = [
        helper.make_tensor("W1", TensorProto.FLOAT, W1.shape, W1.flatten().tolist()),
        helper.make_tensor("b1", TensorProto.FLOAT, b1.shape, b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, W2.shape, W2.flatten().tolist()),
        helper.make_tensor("b2", TensorProto.FLOAT, b2.shape, b2.flatten().tolist()),
    ]

    nodes = [
        helper.make_node("MatMul", ["float_input", "W1"], ["mm1"]),
        helper.make_node("Add", ["mm1", "b1"], ["add1"]),
        helper.make_node("Relu", ["add1"], ["relu1"]),
        helper.make_node("MatMul", ["relu1", "W2"], ["mm2"]),
        helper.make_node("Add", ["mm2", "b2"], ["predicted_ms"]),
    ]

    graph = helper.make_graph(nodes, "sql_cost_mlp", [X_info], [Y_info], initializers)
    model_def = helper.make_model(graph, producer_name="sql-guard", opset_imports=[helper.make_opsetid("", 15)])
    model_def.ir_version = 8
    onnx.checker.check_model(model_def)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(model_def.SerializeToString())
    os.replace(tmp_path, output_path)

def main():
    try:
        print("Попытка загрузки реальных метрик из MySQL performance_schema...")
        df = fetch_mysql_metrics()
        if df.empty:
            raise ValueError("Таблица метрик пуста")
    except Exception as e:
        print(f"Не удалось подключиться к БД ({e}). Используем синтетический датасет...")
        df = generate_synthetic_fallback()

    print(f"Загружено {len(df)} шаблонов запросов. Обучаем MLP...")
    X = np.array([extract_features(normalize_sql(sql)) for sql in df["sql_text"]], dtype=np.float32)
    y = df["avg_ms"].values.astype(np.float32)

    W1, b1, W2, b2 = train_mlp_numpy(X, y)

    output_path = "models/query_cost.onnx"
    export_pure_onnx(W1, b1, W2, b2, output_path)
    print(f"Модель успешно сохранена атомарно в {output_path}")

    session = ort.InferenceSession(output_path)
    test_queries = [
        "SELECT id, email FROM users WHERE status = 'active' LIMIT 50",
        "SELECT u.name, COUNT(o.id) FROM users u JOIN orders o ON u.id = o.user_id GROUP BY u.name ORDER BY COUNT(o.id)",
        "SELECT * FROM transactions t1 JOIN transactions t2 ON t1.parent_id = t2.id JOIN users u ON t1.user_id = u.id GROUP BY u.country",
    ]
    for q in test_queries:
        feat = np.array([extract_features(normalize_sql(q))], dtype=np.float32)
        pred_ms = session.run(None, {"float_input": feat})[0][0][0]
        print(f"SQL: {q[:65]}... -> {pred_ms:.1f} мс")

if __name__ == "__main__":
    main()
