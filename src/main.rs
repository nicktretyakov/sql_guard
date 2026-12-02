mod estimator;

use anyhow::{bail, Result};
use estimator::{QueryDecision, SqlCostEstimator};
use sqlx::mysql::{MySqlPool, MySqlPoolOptions};
use std::env;
use std::sync::Arc;
use std::time::Duration;

struct DatabaseRouter {
    vitess_pool: MySqlPool,
    analytics_pool: MySqlPool,
    estimator: Arc<SqlCostEstimator>,
}

impl DatabaseRouter {
    pub async fn execute_routed(&self, sql: &str, dry_run: bool) -> Result<()> {
        match self.estimator.evaluate(sql).await? {
            QueryDecision::RejectOverload { predicted_ms } => {
                bail!(
                    "Load shedding: запрос отклонен (ожидаемое время {:.1} мс > 5000 мс)",
                    predicted_ms
                );
            }
            QueryDecision::HeavyAnalytics { predicted_ms } => {
                println!(
                    "[OLAP Replica] Ожидаемое время {:.1} мс -> маршрут на аналитическую реплику",
                    predicted_ms
                );
                if !dry_run {
                    let guarded_sql = format!("/*+ MAX_EXECUTION_TIME(10000) */ {}", sql);
                    sqlx::query(&guarded_sql).fetch_all(&self.analytics_pool).await?;
                }
            }
            QueryDecision::FastOltp { predicted_ms } => {
                println!(
                    "[Vitess VTGate] Ожидаемое время {:.1} мс -> быстрый транзакционный путь",
                    predicted_ms
                );
                if !dry_run {
                    sqlx::query(sql).fetch_all(&self.vitess_pool).await?;
                }
            }
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model_path = env::var("MODEL_PATH").unwrap_or_else(|_| "models/query_cost.onnx".to_string());
    let vitess_url = env::var("VITESS_URL")
        .unwrap_or_else(|_| "mysql://app_user:pass@127.0.0.1:15306/main_keyspace".to_string());
    let analytics_url = env::var("ANALYTICS_URL")
        .unwrap_or_else(|_| "mysql://readonly:pass@127.0.0.1:3307/main_keyspace".to_string());
    let dry_run = env::var("DRY_RUN").unwrap_or_else(|_| "true".to_string()) == "true";

    println!("Загрузка ONNX-модели из {} (Pure Rust tract-onnx)...", model_path);
    let estimator = SqlCostEstimator::new(&model_path)?;

    let vitess_pool = MySqlPoolOptions::new()
        .max_connections(50)
        .acquire_timeout(Duration::from_secs(2))
        .connect_lazy(&vitess_url)?;

    let analytics_pool = MySqlPoolOptions::new()
        .max_connections(15)
        .acquire_timeout(Duration::from_secs(5))
        .connect_lazy(&analytics_url)?;

    let router = DatabaseRouter {
        vitess_pool,
        analytics_pool,
        estimator,
    };

    let test_queries = [
        "SELECT id, email FROM users WHERE status = 'active' AND age > 25 LIMIT 50",
        "SELECT u.name, COUNT(o.id) FROM users u JOIN orders o ON u.id = o.user_id GROUP BY u.name ORDER BY COUNT(o.id)",
        "SELECT * FROM transactions t1 JOIN transactions t2 ON t1.parent_id = t2.id JOIN users u ON t1.user_id = u.id GROUP BY u.country",
    ];

    for sql in test_queries {
        println!("\n--- Оценка запроса ---\nSQL: {}", sql);
        if let Err(e) = router.execute_routed(sql, dry_run).await {
            println!("[Blocked] {}", e);
        }
    }

    Ok(())
}
