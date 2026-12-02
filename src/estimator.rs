use anyhow::{anyhow, Result};
use arc_swap::ArcSwap;
use moka::future::Cache;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::mpsc;
use tract_onnx::prelude::*;

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Debug, Clone, Copy)]
pub enum QueryDecision {
    FastOltp { predicted_ms: f32 },
    HeavyAnalytics { predicted_ms: f32 },
    RejectOverload { predicted_ms: f32 },
}

pub struct SqlCostEstimator {
    model_path: PathBuf,
    // Lock-free атомарный контейнер для модели (инференс работает по &self без Mutex)
    model: ArcSwap<RunnableModel>,
    cache: Cache<String, f32>,
}

impl SqlCostEstimator {
    fn build_model(path: &Path) -> Result<RunnableModel> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| anyhow!("Не удалось прочитать ONNX файл {:?}: {}", path, e))?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 8)))
            .map_err(|e| anyhow!("Неверная размерность входа модели: {}", e))?
            .into_optimized()
            .map_err(|e| anyhow!("Ошибка оптимизации графа tract: {}", e))?
            .into_runnable()
            .map_err(|e| anyhow!("Ошибка компиляции модели tract: {}", e))?;

        Ok(model)
    }

    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Arc<Self>> {
        let path_buf = model_path.as_ref().to_path_buf();
        let initial_model = Self::build_model(&path_buf)?;

        let cache = Cache::builder()
            .max_capacity(50_000)
            .time_to_live(Duration::from_secs(600))
            .build();

        let estimator = Arc::new(Self {
            model_path: path_buf,
            model: ArcSwap::from_pointee(initial_model),
            cache,
        });

        Self::spawn_file_watcher(Arc::clone(&estimator))?;

        Ok(estimator)
    }

    fn spawn_file_watcher(estimator: Arc<Self>) -> Result<()> {
        let (tx, mut rx) = mpsc::channel::<()>(16);
        let watch_path = estimator.model_path.clone();

        let target_filename = watch_path
            .file_name()
            .map(|n| n.to_os_string())
            .ok_or_else(|| anyhow!("Некорректный путь к модели: {:?}", watch_path))?;

        let parent_dir = watch_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let mut watcher = RecommendedWatcher::new(
            move |res: notify::Result<notify::Event>| {
                if let Ok(event) = res {
                    let is_target = event
                        .paths
                        .iter()
                        .any(|p| p.file_name() == Some(target_filename.as_os_str()));

                    if is_target {
                        match event.kind {
                            EventKind::Modify(_) | EventKind::Create(_) => {
                                let _ = tx.try_send(());
                            }
                            _ => {}
                        }
                    }
                }
            },
            notify::Config::default(),
        )?;

        watcher.watch(&parent_dir, RecursiveMode::NonRecursive)?;

        tokio::spawn(async move {
            let _watcher = watcher;

            while rx.recv().await.is_some() {
                tokio::time::sleep(Duration::from_millis(500)).await;
                while rx.try_recv().is_ok() {}

                let path_clone = estimator.model_path.clone();

                let reload_result = tokio::task::spawn_blocking(move || {
                    Self::build_model(&path_clone)
                })
                .await;

                match reload_result {
                    Ok(Ok(new_model)) => {
                        estimator.model.store(Arc::new(new_model));
                        estimator.cache.invalidate_all();
                        println!("[Hot Reload] Новая ONNX-модель загружена в tract, кэш очищен.");
                    }
                    Ok(Err(e)) => {
                        eprintln!(
                            "[Hot Reload Error] Ошибка парсинга новой модели (оставляем старую): {}",
                            e
                        );
                    }
                    Err(e) => {
                        eprintln!("[Hot Reload Panic] Сбой потока загрузки: {}", e);
                    }
                }
            }
        });

        Ok(())
    }

    fn normalize_sql(sql: &str) -> String {
        static RE_STR: OnceLock<Regex> = OnceLock::new();
        static RE_NUM: OnceLock<Regex> = OnceLock::new();

        let re_str = RE_STR.get_or_init(|| Regex::new(r"'[^']*'").unwrap());
        let re_num = RE_NUM.get_or_init(|| Regex::new(r"\b\d+\b").unwrap());

        let no_strings = re_str.replace_all(sql, "?");
        re_num.replace_all(&no_strings, "?").to_lowercase()
    }

    fn extract_features(norm_sql: &str) -> Vec<f32> {
        vec![
            norm_sql.len() as f32,
            norm_sql.matches("join").count() as f32,
            norm_sql.matches("select").count() as f32,
            norm_sql.matches("group by").count() as f32,
            norm_sql.matches("order by").count() as f32,
            if norm_sql.contains("like '%") { 1.0 } else { 0.0 },
            if norm_sql.contains("limit") { 1.0 } else { 0.0 },
            norm_sql.matches("or ").count() as f32,
        ]
    }

    pub async fn evaluate(&self, raw_sql: &str) -> Result<QueryDecision> {
        let fingerprint = Self::normalize_sql(raw_sql);

        let predicted_ms = if let Some(cached_ms) = self.cache.get(&fingerprint).await {
            cached_ms
        } else {
            let features = Self::extract_features(&fingerprint);
            let active_model = self.model.load_full();

            let ms = tokio::task::spawn_blocking(move || -> Result<f32> {
                // Создаем тензор [1, 8] на чистом Rust без AVX2 и внешних .so
                let input_tensor: Tensor =
                    tract_ndarray::Array2::from_shape_vec((1, features.len()), features)
                        .map_err(|e| anyhow!("Ошибка формы входного тензора: {}", e))?
                        .into();

                let outputs = active_model
                    .run(tvec!(input_tensor.into()))
                    .map_err(|e| anyhow!("Ошибка инференса tract: {}", e))?;

                let view = outputs[0]
                    .to_array_view::<f32>()
                    .map_err(|e| anyhow!("Ошибка извлечения выходного тензора: {}", e))?;

                Ok(*view.iter().next().unwrap_or(&0.0))
            })
            .await??;

            self.cache.insert(fingerprint, ms).await;
            ms
        };

        Ok(match predicted_ms {
            ms if ms > 5000.0 => QueryDecision::RejectOverload { predicted_ms: ms },
            ms if ms > 200.0 => QueryDecision::HeavyAnalytics { predicted_ms: ms },
            ms => QueryDecision::FastOltp { predicted_ms: ms },
        })
    }
}
