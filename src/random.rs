//! 移植元: https://maspypy.github.io/library/random/base.hpp

use std::cell::Cell;
use std::time::{SystemTime, UNIX_EPOCH};

// region: Rng
thread_local! {
    static RNG_STATE: Cell<u64> = Cell::new(
        (SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 | 1)
            .wrapping_mul(10150724397891781847),
    );
}

/// 実行ごとに種が変わる 64bit 乱数(xorshift)。ハッシュの基数などに使う。
/// 種を時刻から取るので、ハック(狙い撃ちの入力)に強い。
pub fn rng_64() -> u64 {
    RNG_STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 7;
        x ^= x >> 9;
        s.set(x);
        x
    })
}

/// 乱数の種を決める。同じ種なら同じ乱数の列になるので、ストレステストで食い違った入力を作り直せる。
pub fn rng_seed(seed: u64) {
    // splitmix64 で混ぜる。全単射なので、違う種(42 と 43 など)が同じ状態にならない。
    // xorshift は状態が 0 だと進まないので、0 になる 1 通りだけ 1 に置き換える
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    RNG_STATE.with(|s| s.set(z.max(1)));
}

/// [0, lim) の乱数。
pub fn rng(lim: u64) -> u64 {
    assert!(lim > 0);
    rng_64() % lim
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_seed_repeats_sequence() {
        rng_seed(42);
        let a: Vec<u64> = (0..5).map(|_| rng_64()).collect();
        rng_seed(42);
        let b: Vec<u64> = (0..5).map(|_| rng_64()).collect();
        assert_eq!(a, b);
        // 隣り合う種でも別の列になる(crs は種を 1, 2, 3, ... と渡す)
        let firsts: std::collections::HashSet<u64> = (0..1000)
            .map(|k| {
                rng_seed(k);
                rng_64()
            })
            .collect();
        assert_eq!(firsts.len(), 1000);
    }
}
