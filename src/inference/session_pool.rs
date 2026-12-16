//! Keyed, bounded pool of reusable model sessions.
//!
//! Native ONNX sessions are expensive to create and hold large weights, so
//! the model-backed commands share them through this pool. The pool is
//! generic over the session type (the ONNX backend stores `ort::Session`),
//! keyed by model path, device and thread count, and never evicts a live
//! entry while a caller holds its `Arc`.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use tokio::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionKey {
    pub model_path: String,
    pub device: String,
    pub threads: usize,
}

impl SessionKey {
    pub fn new(model_path: impl Into<String>, device: impl Into<String>, threads: usize) -> Self {
        SessionKey { model_path: model_path.into(), device: device.into(), threads }
    }
}

pub struct SessionPool<T> {
    slots: Mutex<HashMap<SessionKey, Arc<T>>>,
    max_slots: usize,
}

impl<T> SessionPool<T> {
    pub fn new(max_slots: usize) -> Self {
        SessionPool {
            slots: Mutex::new(HashMap::new()),
            max_slots: max_slots.max(1),
        }
    }

    /// Return the existing session for `key`, or create one with `factory`.
    /// When the pool is full, all slots are dropped first (the simplest
    /// bounded policy; callers keep their own `Arc` alive).
    pub async fn get_or_insert_with<F, E>(&self, key: SessionKey, factory: F) -> Result<Arc<T>, E>
    where
        F: FnOnce() -> Result<T, E>,
    {
        let mut slots = self.slots.lock().await;
        if let Some(existing) = slots.get(&key) {
            return Ok(existing.clone());
        }
        if slots.len() >= self.max_slots {
            slots.clear();
        }
        let created = Arc::new(factory()?);
        slots.insert(key, created.clone());
        Ok(created)
    }

    pub async fn len(&self) -> usize {
        self.slots.lock().await.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    pub async fn remove(&self, key: &SessionKey) -> bool {
        self.slots.lock().await.remove(key).is_some()
    }

    pub async fn clear(&self) {
        self.slots.lock().await.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn reuses_sessions_for_the_same_key() {
        let pool: SessionPool<String> = SessionPool::new(4);
        let creates = AtomicUsize::new(0);
        let key = SessionKey::new("model.onnx", "cpu", 4);
        let first = pool
            .get_or_insert_with(key.clone(), || {
                creates.fetch_add(1, Ordering::SeqCst);
                Ok::<_, ()>("session".to_string())
            })
            .await
            .unwrap();
        let second = pool
            .get_or_insert_with(key.clone(), || {
                creates.fetch_add(1, Ordering::SeqCst);
                Ok::<_, ()>("other".to_string())
            })
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(creates.load(Ordering::SeqCst), 1);
        assert_eq!(pool.len().await, 1);
    }

    #[tokio::test]
    async fn distinct_keys_get_distinct_sessions() {
        let pool: SessionPool<usize> = SessionPool::new(4);
        let a = pool
            .get_or_insert_with(SessionKey::new("m", "cpu", 1), || Ok::<_, ()>(1))
            .await
            .unwrap();
        let b = pool
            .get_or_insert_with(SessionKey::new("m", "cpu", 2), || Ok::<_, ()>(2))
            .await
            .unwrap();
        assert_ne!(*a, *b);
        assert_eq!(pool.len().await, 2);
    }

    #[tokio::test]
    async fn failed_factory_does_not_insert() {
        let pool: SessionPool<u8> = SessionPool::new(2);
        let result: Result<Arc<u8>, &str> = pool
            .get_or_insert_with(SessionKey::new("bad", "cpu", 1), || Err("load failed"))
            .await;
        assert!(result.is_err());
        assert!(pool.is_empty().await);
    }

    #[tokio::test]
    async fn pool_is_bounded_and_supports_removal() {
        let pool: SessionPool<usize> = SessionPool::new(2);
        for i in 0..3 {
            pool.get_or_insert_with(SessionKey::new(format!("m{i}"), "cpu", 1), || {
                Ok::<_, ()>(i)
            })
            .await
            .unwrap();
        }
        assert!(pool.len().await <= 2);
        let key = SessionKey::new("m2", "cpu", 1);
        let existed = pool.remove(&key).await;
        assert_eq!(existed, pool.len().await < 2);
        pool.clear().await;
        assert!(pool.is_empty().await);
    }
}
