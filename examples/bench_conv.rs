use ac_library::ModInt998244353 as Mint;
use std::time::Instant;

fn main() {
    let n = 1 << 19;
    let mut x = 88172645463325252u64;
    let mut r = || {
        x ^= x << 7;
        x ^= x >> 9;
        Mint::new(x % 998244353)
    };
    let a: Vec<Mint> = (0..n).map(|_| r()).collect();
    let b: Vec<Mint> = (0..n).map(|_| r()).collect();
    for round in 0..3 {
        let t = Instant::now();
        let c1 = ac_library::convolution(&a, &b);
        let t1 = t.elapsed();
        let t = Instant::now();
        let c2 = cp_library_rs::poly::ntt::convolution(&a, &b);
        let t2 = t.elapsed();
        assert_eq!(c1, c2);
        println!("round {round}: n = 2^19  ACL {:?}  ours {:?}", t1, t2);
    }
}
