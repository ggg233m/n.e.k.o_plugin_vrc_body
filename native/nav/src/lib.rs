//! 有向非负权 CSR 最短路。拓扑、代价和障碍物规则仍由导航端生成。
use std::{cmp::Reverse, collections::BinaryHeap, slice};

fn search(
    offsets: &[i32],
    cols: &[i32],
    weights: &[f64],
    start: usize,
    dist: &mut [f64],
    mut pred: Option<&mut [i32]>,
) -> bool {
    let n = dist.len();
    if start >= n
        || offsets.len() != n + 1
        || offsets[0] != 0
        || offsets[n] as usize != cols.len()
        || weights.len() != cols.len()
        || pred.as_ref().is_some_and(|p| p.len() != n)
    {
        return false;
    }
    dist.fill(f64::INFINITY);
    if let Some(p) = &mut pred {
        p.fill(-9999);
    }
    dist[start] = 0.0;
    // 非负浮点数的位模式与数值同序。和 SciPy 一致，等距时先取编号较大的点，
    // 仅严格改善时换前驱，避免对称走廊的路径左右翻转。
    let mut queue = BinaryHeap::new();
    queue.push((Reverse(0_u64), start));
    while let Some((Reverse(bits), u)) = queue.pop() {
        let du = f64::from_bits(bits);
        if du > dist[u] {
            continue;
        }
        let first = offsets[u] as usize;
        let last = offsets[u + 1] as usize;
        if first > last || last > cols.len() {
            return false;
        }
        for i in first..last {
            let v = cols[i] as usize;
            let w = weights[i];
            if v >= n || !w.is_finite() || w < 0.0 {
                return false;
            }
            let next = du + w;
            if next < dist[v] {
                dist[v] = next;
                if let Some(p) = &mut pred {
                    p[v] = u as i32;
                }
                queue.push((Reverse(next.to_bits()), v));
            }
        }
    }
    true
}

/// # Safety
/// 调用方保证各缓冲区按类型对齐且长度分别为 n+1、m、m、n、n。
/// 输入调用期间不可修改，输出独占且与其他缓冲区不重叠，pred 可为空。
#[no_mangle]
pub unsafe extern "C" fn nav_dijkstra_v1(
    n: usize,
    m: usize,
    offsets: *const i32,
    cols: *const i32,
    weights: *const f64,
    start: usize,
    dist: *mut f64,
    pred: *mut i32,
) -> bool {
    if n > i32::MAX as usize
        || m > i32::MAX as usize
        || start >= n
        || offsets.is_null()
        || cols.is_null()
        || weights.is_null()
        || dist.is_null()
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        search(
            slice::from_raw_parts(offsets, n + 1),
            slice::from_raw_parts(cols, m),
            slice::from_raw_parts(weights, m),
            start,
            slice::from_raw_parts_mut(dist, n),
            (!pred.is_null()).then(|| slice::from_raw_parts_mut(pred, n)),
        )
    })
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_tie_and_disconnected() {
        let mut d = [0.; 5];
        let mut pred = [0; 5];
        let offsets = [0, 2, 3, 4, 4, 4];
        let cols = [1, 2, 3, 3];
        assert!(search(
            &offsets,
            &cols,
            &[1.; 4],
            0,
            &mut d,
            Some(&mut pred)
        ));
        assert_eq!(pred, [-9999, 0, 0, 2, -9999]);
        assert_eq!(d, [0., 1., 1., 2., f64::INFINITY]);
        assert!(search(&offsets, &cols, &[1.; 4], 3, &mut d, None));
        assert!(d[0].is_infinite());
    }

    #[test]
    fn invalid_buffers_and_weights() {
        let mut d = [0.; 2];
        for w in [-1., f64::NAN, f64::INFINITY] {
            assert!(!search(&[0, 1, 1], &[1], &[w], 0, &mut d, None));
        }
        assert!(!search(&[0, 1, 1], &[-1], &[1.], 0, &mut d, None));
        assert!(!search(&[0, 3, 1], &[1], &[1.], 0, &mut d, None));
    }
}
