use std::time::Instant;

// region: Annealing
/// 経過時間を、制限時間に対する割合 (0.0〜1.0) で返すタイマー。
pub struct Timer {
    start: Instant,
    limit: f64,
}

impl Timer {
    /// limit: 探索に使う秒数(制限時間より少し短くする)
    pub fn new(limit: f64) -> Self {
        Timer {
            start: Instant::now(),
            limit,
        }
    }
    pub fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    /// 0.0(開始)〜1.0(制限時間)。温度を下げるのに使う
    pub fn progress(&self) -> f64 {
        (self.elapsed() / self.limit).min(1.0)
    }
    pub fn is_over(&self) -> bool {
        self.elapsed() >= self.limit
    }
}

/// シードを決められる速い乱数(xorshift64)。同じシードなら同じ乱数の列になる
pub struct Xorshift(u64);

impl Xorshift {
    pub fn new(seed: u64) -> Self {
        Xorshift(seed.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// [l, r) の整数
    pub fn range(&mut self, l: usize, r: usize) -> usize {
        l + (self.next_u64() % (r - l) as u64) as usize
    }
    /// [0, 1) の実数
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// 焼きなましで扱う解。評価は「小さいほど良い」に揃える(最大化なら符号を反転する)
pub trait Annealing {
    /// 近傍の 1 手(例: 2-opt なら (i, j))
    type Move;
    /// 1 手をランダムに選び、適用したときの評価の変化量(新 − 旧)と一緒に返す。解はまだ変えない
    fn propose(&self, rng: &mut Xorshift) -> (Self::Move, f64);
    /// 受け入れた 1 手を解に適用する
    fn apply(&mut self, mv: Self::Move);
    /// 解の評価を最初から計算し直す。実装すると、debug ビルドでは受け入れた手ごとに
    /// propose の変化量と照合し、食い違えば止まる(毎回計算し直すので遅くなる)。release では呼ばない
    fn score(&self) -> f64 {
        f64::NAN
    }
}

/// 焼きなまし(最小化)。温度は t0 から t1 へ指数的に下げる。回した回数を返す。
/// t0 = t1 = 0 に近づけると山登り法と同じになる(悪くなる手を受け入れない)
pub fn annealing<S: Annealing>(s: &mut S, rng: &mut Xorshift, timer: &Timer, t0: f64, t1: f64) -> usize {
    let mut iter = 0;
    let mut temp = t0;
    loop {
        // 時間を見るのは 256 回に 1 回(毎回見ると遅い)
        if iter & 255 == 0 {
            if timer.is_over() {
                break;
            }
            temp = t0 * (t1 / t0).powf(timer.progress());
        }
        iter += 1;
        let (mv, delta) = s.propose(rng);
        // 良くなる手は必ず、悪くなる手は確率 exp(-delta / temp) で受け入れる
        if delta <= 0.0 || rng.f64() < (-delta / temp).exp() {
            let before = if cfg!(debug_assertions) { s.score() } else { f64::NAN };
            s.apply(mv);
            if !before.is_nan() {
                let after = s.score();
                assert!(
                    (before + delta - after).abs() <= 1e-6 * after.abs().max(1.0),
                    "propose の変化量 {delta} が、score の差 {} と合わない",
                    after - before
                );
            }
        }
    }
    iter
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    // 数直線上の x を 0 へ近づける。評価は |x|。wrong なら変化量をわざと 2 倍にずらす
    struct Line {
        x: i64,
        wrong: bool,
    }
    impl Annealing for Line {
        type Move = i64;
        fn propose(&self, rng: &mut Xorshift) -> (i64, f64) {
            let d = if rng.range(0, 2) == 0 { -1 } else { 1 };
            let delta = ((self.x + d).abs() - self.x.abs()) as f64;
            (d, if self.wrong { delta * 2.0 } else { delta })
        }
        fn apply(&mut self, d: i64) {
            self.x += d;
        }
        fn score(&self) -> f64 {
            self.x.abs() as f64
        }
    }

    #[test]
    fn annealing_reaches_optimum() {
        let mut s = Line { x: 100, wrong: false };
        annealing(&mut s, &mut Xorshift::new(1), &Timer::new(0.05), 1.0, 0.01);
        assert!(s.x.abs() <= 1);
    }

    #[test]
    #[should_panic(expected = "合わない")]
    fn annealing_catches_wrong_delta() {
        let mut s = Line { x: 100, wrong: true };
        annealing(&mut s, &mut Xorshift::new(1), &Timer::new(0.05), 1.0, 0.01);
    }
}
