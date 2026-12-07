use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::time::Instant;

fn seq() {
    let n = 1_000_000u64;
    for round in 0..3 {
        let t = Instant::now();
        let mut h: HashMap<u64, u32> = HashMap::with_capacity(n as usize);
        (0..n).for_each(|k| *h.entry(k * 8).or_default() += 1);
        let s1: u64 = (0..2 * n).map(|k| h.get(&(k * 4)).copied().unwrap_or(0) as u64).sum();
        let t1 = t.elapsed();
        let t = Instant::now();
        let mut f: FxHashMap<u64, u32> = FxHashMap::default();
        f.reserve(n as usize);
        (0..n).for_each(|k| *f.entry(k * 8).or_default() += 1);
        let s3: u64 = (0..2 * n).map(|k| f.get(&(k * 4)).copied().unwrap_or(0) as u64).sum();
        let t3 = t.elapsed();
        assert!(s1 == s3);
        println!(
            "round {round} [8 の倍数キー・事前確保]: std {:?}  FxHashMap {:?}",
            t1, t3
        );
    }
}

fn main() {
    seq();
    let n = 1_000_000;
    let mut x = 88172645463325252u64;
    let keys: Vec<u64> = (0..n)
        .map(|_| {
            x ^= x << 7;
            x ^= x >> 9;
            x
        })
        .collect();
    for round in 0..3 {
        let t = Instant::now();
        let mut h: HashMap<u64, u32> = HashMap::new();
        for &k in &keys {
            *h.entry(k).or_default() += 1;
        }
        let s1: u64 = keys
            .iter()
            .map(|k| h[k] as u64 + h.get(&(k ^ 1)).copied().unwrap_or(0) as u64)
            .sum();
        let t1 = t.elapsed();
        let t = Instant::now();
        let mut f: FxHashMap<u64, u32> = FxHashMap::default();
        for &k in &keys {
            *f.entry(k).or_default() += 1;
        }
        let s3: u64 = keys
            .iter()
            .map(|k| f[k] as u64 + f.get(&(k ^ 1)).copied().unwrap_or(0) as u64)
            .sum();
        let t3 = t.elapsed();
        assert_eq!(s1, s3);
        println!("round {round} [乱数キー]: std {:?}  FxHashMap {:?}", t1, t3);
    }
}
