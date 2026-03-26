use axon_cache::arena::KvArena;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::sync::Arc;

fn bench_kv_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("kv_cache_allocation");

    for &slots in &[64usize, 256, 1024] {
        let arena = Arc::new(KvArena::new(slots * 1000));

        group.bench_with_input(
            BenchmarkId::new("arena_alloc", slots),
            &slots,
            |b, &s| {
                b.iter(|| {
                    arena.reset(); // reset before each measurement group
                    arena.allocate(s).unwrap()
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("box_alloc", slots),
            &slots,
            |b, &s| {
                b.iter(|| {
                    let v: Box<[f32]> = vec![0.0f32; s].into_boxed_slice();
                    v
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_kv_cache);
criterion_main!(benches);
