//! 移植元: https://maspypy.github.io/library/ds/rollback_array.hpp

// region: RollbackArray
/// 書き換えの履歴を持ち、好きな時点まで巻き戻せる配列。
/// `time()` で今の時点を覚えておき、`rollback(t)` でその時点に戻す。
pub struct RollbackArray<T> {
    dat: Vec<T>,
    history: Vec<(usize, T)>,
}

impl<T: Clone> RollbackArray<T> {
    pub fn new(dat: Vec<T>) -> Self {
        RollbackArray {
            dat,
            history: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dat.is_empty()
    }

    /// 今までの書き換え回数。`rollback` に渡す時点として使う。
    pub fn time(&self) -> usize {
        self.history.len()
    }

    /// 時点 t(`time()` の戻り値)まで巻き戻す。
    pub fn rollback(&mut self, t: usize) {
        assert!(t <= self.time());
        while self.history.len() > t {
            let (i, v) = self.history.pop().unwrap();
            self.dat[i] = v;
        }
    }

    pub fn get(&self, i: usize) -> &T {
        &self.dat[i]
    }

    pub fn set(&mut self, i: usize, x: T) {
        let old = std::mem::replace(&mut self.dat[i], x);
        self.history.push((i, old));
    }

    pub fn as_slice(&self) -> &[T] {
        &self.dat
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_restores_snapshots() {
        let mut a = RollbackArray::new(vec![0; 5]);
        let mut snaps = vec![(a.time(), a.as_slice().to_vec())];
        for k in 1..20 {
            a.set(k * 7 % 5, k);
            snaps.push((a.time(), a.as_slice().to_vec()));
        }
        for (t, want) in snaps.into_iter().rev().step_by(3) {
            a.rollback(t);
            assert_eq!(a.as_slice(), &want[..]);
        }
    }
}
