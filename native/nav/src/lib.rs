//! 导航热路径的原生 Rust 内核（通过 ctypes CDLL 调用自动释放 GIL）。
//! 所有符号按缓冲区契约版本化，异常或不支持布局返回 false 由调用方安全回退 Python。
use std::{cmp::Reverse, collections::BinaryHeap, f64::consts::SQRT_2, slice};

const DIRS8: [(isize, isize, f64); 8] = [
    (-1, -1, SQRT_2),
    (-1, 0, 1.0),
    (-1, 1, SQRT_2),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, SQRT_2),
    (1, 0, 1.0),
    (1, 1, SQRT_2),
];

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

fn grid_geodesic(mask: &[u8], h: usize, w: usize, sr: usize, sc: usize, out: &mut [f32]) -> bool {
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if hw == 0 || sr >= h || sc >= w || mask.len() != hw || out.len() != hw {
        return false;
    }
    let mut dist = vec![f64::INFINITY; hw];
    let start = sr * w + sc;
    dist[start] = 0.0;
    let mut queue = BinaryHeap::new();
    queue.push((Reverse(0_u64), start));
    let hi = h as isize;
    let wi = w as isize;
    while let Some((Reverse(bits), u)) = queue.pop() {
        let du = f64::from_bits(bits);
        if du > dist[u] {
            continue;
        }
        let r = (u / w) as isize;
        let c = (u % w) as isize;
        for (dr, dc, step) in DIRS8 {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= hi || nc < 0 || nc >= wi {
                continue;
            }
            let v = (nr as usize) * w + (nc as usize);
            if mask[v] == 0 {
                continue;
            }
            let next = du + step;
            if next < dist[v] {
                dist[v] = next;
                queue.push((Reverse(next.to_bits()), v));
            }
        }
    }
    for (o, &d) in out.iter_mut().zip(dist.iter()) {
        *o = d as f32;
    }
    true
}

/// 直接在二维布尔掩码上运行 8 邻域 Dijkstra（免构建 CSR 拓扑，释放 GIL）。
///
/// # Safety
/// `mask` 与 `dist_out` 必须分别指向长度为 `h * w` 的有效对齐缓冲区。
#[no_mangle]
pub unsafe extern "C" fn nav_grid_geodesic_v1(
    mask: *const u8,
    h: usize,
    w: usize,
    sr: usize,
    sc: usize,
    dist_out: *mut f32,
) -> bool {
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if hw == 0 || sr >= h || sc >= w || mask.is_null() || dist_out.is_null() {
        return false;
    }
    std::panic::catch_unwind(|| {
        grid_geodesic(
            slice::from_raw_parts(mask, hw),
            h,
            w,
            sr,
            sc,
            slice::from_raw_parts_mut(dist_out, hw),
        )
    })
    .unwrap_or(false)
}

fn grid_dijkstra_target(
    cost: &[f64],
    h: usize,
    w: usize,
    sr: usize,
    sc: usize,
    tr: usize,
    tc: usize,
    path_r: &mut [i32],
    path_c: &mut [i32],
) -> Option<usize> {
    let hw = h.checked_mul(w)?;
    if hw == 0
        || hw > i32::MAX as usize
        || sr >= h
        || sc >= w
        || tr >= h
        || tc >= w
        || cost.len() != hw
        || path_r.len() != path_c.len()
    {
        return None;
    }
    let start = sr * w + sc;
    let target = tr * w + tc;
    if !cost[target].is_finite() {
        return Some(0);
    }
    // 校验所有有限代价严格为正（与 _astar_scipy 行为一致：存在 <=0 时回退 Python heapq）。
    let mut any_finite = false;
    for &c in cost {
        if c.is_finite() {
            if c <= 0.0 {
                return None;
            }
            any_finite = true;
        }
    }
    if !any_finite {
        return None;
    }
    if start == target {
        if path_r.is_empty() {
            return None;
        }
        path_r[0] = sr as i32;
        path_c[0] = sc as i32;
        return Some(1);
    }
    let start_forced = !cost[start].is_finite();
    let mut dist = vec![f64::INFINITY; hw];
    let mut pred = vec![-1_i32; hw];
    dist[start] = 0.0;
    let mut queue = BinaryHeap::new();
    queue.push((Reverse(0_u64), start));
    let hi = h as isize;
    let wi = w as isize;
    while let Some((Reverse(bits), u)) = queue.pop() {
        let du = f64::from_bits(bits);
        if du > dist[u] {
            continue;
        }
        // 目标出队时其最短路已严格收敛（全部边权 > 0），且平面下标与行主序 CSR 编号同序，
        // 决胜次序与 SciPy / nav_dijkstra_v1 逐位一致。
        if u == target {
            break;
        }
        let r = (u / w) as isize;
        let c = (u % w) as isize;
        for (dr, dc, step) in DIRS8 {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= hi || nc < 0 || nc >= wi {
                continue;
            }
            let v = (nr as usize) * w + (nc as usize);
            if start_forced && v == start {
                continue;
            }
            let cv = cost[v];
            if !cv.is_finite() {
                continue;
            }
            let next = du + step * cv;
            if next < dist[v] {
                dist[v] = next;
                pred[v] = u as i32;
                queue.push((Reverse(next.to_bits()), v));
            }
        }
    }
    if !dist[target].is_finite() {
        return Some(0);
    }
    let mut rev_path = Vec::with_capacity(256);
    let mut cur = target as i32;
    while cur >= 0 {
        rev_path.push(cur as usize);
        if cur as usize == start {
            break;
        }
        cur = pred[cur as usize];
        if rev_path.len() > hw {
            return None;
        }
    }
    if rev_path.last().copied() != Some(start) {
        return Some(0);
    }
    let plen = rev_path.len();
    if plen > path_r.len() {
        return None;
    }
    for (dst_i, &flat) in rev_path.iter().rev().enumerate() {
        path_r[dst_i] = (flat / w) as i32;
        path_c[dst_i] = (flat % w) as i32;
    }
    Some(plen)
}

/// 二维加权网格 Dijkstra（目标出队即停，免构建 CSR / CRC32，与 SciPy 路径逐位一致）。
///
/// # Safety
/// 调用方保证 `cost` 长度 `h * w`，`path_r`/`path_c` 长度 `path_cap`，`path_len_out` 有效。
#[no_mangle]
pub unsafe extern "C" fn nav_grid_dijkstra_target_v1(
    cost: *const f64,
    h: usize,
    w: usize,
    sr: usize,
    sc: usize,
    tr: usize,
    tc: usize,
    path_r: *mut i32,
    path_c: *mut i32,
    path_cap: usize,
    path_len_out: *mut usize,
) -> bool {
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if hw == 0
        || cost.is_null()
        || path_r.is_null()
        || path_c.is_null()
        || path_len_out.is_null()
        || path_cap == 0
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        let Some(plen) = grid_dijkstra_target(
            slice::from_raw_parts(cost, hw),
            h,
            w,
            sr,
            sc,
            tr,
            tc,
            slice::from_raw_parts_mut(path_r, path_cap),
            slice::from_raw_parts_mut(path_c, path_cap),
        ) else {
            return false;
        };
        *path_len_out = plen;
        true
    })
    .unwrap_or(false)
}

fn frontier_erode(
    geo: &[f32],
    grid: Option<&[u8]>,
    free_val: u8,
    h: usize,
    w: usize,
    er: &[i32],
    ec: &[i32],
    kr: &[i32],
    kc: &[i32],
    big: f32,
    out_min: &mut [f32],
    out_r: &mut [i32],
    out_c: &mut [i32],
) -> bool {
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if geo.len() != hw
        || grid.is_some_and(|g| g.len() != hw)
        || er.len() != ec.len()
        || er.len() != out_min.len()
        || er.len() != out_r.len()
        || er.len() != out_c.len()
        || kr.len() != kc.len()
    {
        return false;
    }
    let hi = h as isize;
    let wi = w as isize;
    for i in 0..er.len() {
        let r0 = er[i] as isize;
        let c0 = ec[i] as isize;
        let mut best = big;
        let mut br: i32 = -1;
        let mut bc: i32 = -1;
        for j in 0..kr.len() {
            let nr = r0 + kr[j] as isize;
            let nc = c0 + kc[j] as isize;
            if nr >= 0 && nr < hi && nc >= 0 && nc < wi {
                let idx = (nr as usize) * w + (nc as usize);
                if let Some(gr) = grid {
                    if gr[idx] != free_val {
                        continue;
                    }
                }
                let v = geo[idx];
                if v.is_finite()
                    && (v < best
                        || (v == best
                            && best < big
                            && ((nr as i32) < br || ((nr as i32) == br && (nc as i32) < bc))))
                {
                    best = v;
                    br = nr as i32;
                    bc = nc as i32;
                }
            }
        }
        out_min[i] = best;
        out_r[i] = br;
        out_c[i] = bc;
    }
    true
}

/// 仅在前沿边缘点上求椭圆邻域测地距离最小值与字典序最小 argmin 坐标
/// （可选直接按 `grid == free_val` 过滤，免整图 `geo_f` 拷贝与 Python 窗口二次扫描）。
///
/// # Safety
/// 调用方保证所有输入/输出缓冲区按声明长度对齐有效；`grid` 可为空。
#[no_mangle]
pub unsafe extern "C" fn nav_frontier_erode_v2(
    geo: *const f32,
    grid: *const u8,
    free_val: u8,
    h: usize,
    w: usize,
    er: *const i32,
    ec: *const i32,
    n_edges: usize,
    kr: *const i32,
    kc: *const i32,
    n_ker: usize,
    big: f32,
    out_min: *mut f32,
    out_r: *mut i32,
    out_c: *mut i32,
) -> bool {
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if hw == 0 || geo.is_null() {
        return false;
    }
    if n_edges == 0 {
        return true;
    }
    if er.is_null()
        || ec.is_null()
        || out_min.is_null()
        || out_r.is_null()
        || out_c.is_null()
        || (n_ker > 0 && (kr.is_null() || kc.is_null()))
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        frontier_erode(
            slice::from_raw_parts(geo, hw),
            (!grid.is_null()).then(|| slice::from_raw_parts(grid, hw)),
            free_val,
            h,
            w,
            slice::from_raw_parts(er, n_edges),
            slice::from_raw_parts(ec, n_edges),
            if n_ker == 0 { &[] } else { slice::from_raw_parts(kr, n_ker) },
            if n_ker == 0 { &[] } else { slice::from_raw_parts(kc, n_ker) },
            big,
            slice::from_raw_parts_mut(out_min, n_edges),
            slice::from_raw_parts_mut(out_r, n_edges),
            slice::from_raw_parts_mut(out_c, n_edges),
        )
    })
    .unwrap_or(false)
}

fn ray_veto(
    acc_o: &[f64],
    ray_hit: &[i32],
    ray_mis: &[i32],
    walk_line: Option<&[u8]>,
    z_layers: usize,
    hw: usize,
    min_pts_thr: f64,
    ray_beta: f64,
    ray_walk_w: f32,
    veto_out: &mut [u8],
) -> bool {
    let Some(zhw) = z_layers.checked_mul(hw) else {
        return false;
    };
    if acc_o.len() != hw
        || ray_hit.len() != zhw
        || ray_mis.len() != zhw
        || veto_out.len() != hw
        || walk_line.is_some_and(|w| w.len() != hw)
    {
        return false;
    }
    let beta_f32 = ray_beta as f32;
    for idx in 0..hw {
        if !(acc_o[idx] > min_pts_thr) {
            veto_out[idx] = 0;
            continue;
        }
        let wv = match walk_line {
            Some(wl) if wl[idx] != 0 => ray_walk_w,
            _ => 0.0_f32,
        };
        let mut has_hit = false;
        let mut survives = false;
        for z in 0..z_layers {
            let off = z * hw + idx;
            let h_i = ray_hit[off];
            if h_i > 0 {
                has_hit = true;
                let hit = h_i as f32;
                let mis = (ray_mis[off] as f32) + wv;
                if mis < beta_f32 * hit {
                    survives = true;
                    break;
                }
            }
        }
        veto_out[idx] = u8::from(has_hit && !survives);
    }
    true
}

/// 逐格 Z 层早退的射线看穿否决（免去 17 层花式索引与 85 次临时数组分配，释放 GIL）。
///
/// # Safety
/// 调用方保证各数组按声明长度有效，`walk_line` 可为空。
#[no_mangle]
pub unsafe extern "C" fn nav_ray_veto_v1(
    acc_o: *const f64,
    ray_hit: *const i32,
    ray_mis: *const i32,
    walk_line: *const u8,
    z_layers: usize,
    hw: usize,
    min_pts_thr: f64,
    ray_beta: f64,
    ray_walk_w: f32,
    veto_out: *mut u8,
) -> bool {
    let Some(zhw) = z_layers.checked_mul(hw) else {
        return false;
    };
    if hw == 0
        || acc_o.is_null()
        || veto_out.is_null()
        || (zhw > 0 && (ray_hit.is_null() || ray_mis.is_null()))
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        ray_veto(
            slice::from_raw_parts(acc_o, hw),
            if zhw == 0 { &[] } else { slice::from_raw_parts(ray_hit, zhw) },
            if zhw == 0 { &[] } else { slice::from_raw_parts(ray_mis, zhw) },
            (!walk_line.is_null()).then(|| slice::from_raw_parts(walk_line, hw)),
            z_layers,
            hw,
            min_pts_thr,
            ray_beta,
            ray_walk_w,
            slice::from_raw_parts_mut(veto_out, hw),
        )
    })
    .unwrap_or(false)
}

/// 原地批量散射射线体素计数（替代 np.concatenate + 锁 GIL 的 np.add.at）。
///
/// # Safety
/// `acc` 长度 `acc_len`；`ptrs`/`lens`/`offsets`/`signs` 长度 `n_items`，非空项指向有效 `i32` 切片。
#[no_mangle]
pub unsafe extern "C" fn nav_scatter_ray_v1(
    acc: *mut i32,
    acc_len: usize,
    ptrs: *const usize,
    lens: *const usize,
    offsets: *const i64,
    signs: *const i32,
    n_items: usize,
) -> bool {
    if n_items == 0 {
        return true;
    }
    if acc.is_null() || ptrs.is_null() || lens.is_null() || offsets.is_null() || signs.is_null() {
        return false;
    }
    std::panic::catch_unwind(|| {
        let out = slice::from_raw_parts_mut(acc, acc_len);
        let p_arr = slice::from_raw_parts(ptrs, n_items);
        let l_arr = slice::from_raw_parts(lens, n_items);
        let o_arr = slice::from_raw_parts(offsets, n_items);
        let s_arr = slice::from_raw_parts(signs, n_items);
        let lim = acc_len as i64;
        for k in 0..n_items {
            let n = l_arr[k];
            if n == 0 {
                continue;
            }
            let ptr = p_arr[k] as *const i32;
            if ptr.is_null() {
                return false;
            }
            let idx = slice::from_raw_parts(ptr, n);
            let off = o_arr[k];
            let sg = s_arr[k];
            for &v in idx {
                let pos = (v as i64) + off;
                if pos < 0 || pos >= lim {
                    return false;
                }
                out[pos as usize] = out[pos as usize].wrapping_add(sg);
            }
        }
        true
    })
    .unwrap_or(false)
}

/// 原地批量散射累加器槽（支持无权 `val_kind=0`、`i32` 权重 `val_kind=1`、`f64` 权重 `val_kind=2`）。
/// 免去 np.concatenate、临时 _buf 与 copyto/negative 循环，同时释放 GIL。
///
/// # Safety
/// `acc` 长度 `h * w`，各指针数组长度 `n_items`，非空项指向对应类型与长度的有效对齐切片。
#[no_mangle]
pub unsafe extern "C" fn nav_scatter_acc_v1(
    acc: *mut f64,
    h: usize,
    w: usize,
    x0: i64,
    y0: i64,
    ix_ptrs: *const usize,
    iy_ptrs: *const usize,
    val_ptrs: *const usize,
    lens: *const usize,
    sx: *const i64,
    sy: *const i64,
    signs: *const f64,
    n_items: usize,
    val_kind: i32,
) -> bool {
    if n_items == 0 {
        return true;
    }
    let Some(hw) = h.checked_mul(w) else {
        return false;
    };
    if hw == 0
        || acc.is_null()
        || ix_ptrs.is_null()
        || iy_ptrs.is_null()
        || lens.is_null()
        || sx.is_null()
        || sy.is_null()
        || signs.is_null()
        || (val_kind != 0 && val_ptrs.is_null())
        || !(0..=2).contains(&val_kind)
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        let out = slice::from_raw_parts_mut(acc, hw);
        let ixp = slice::from_raw_parts(ix_ptrs, n_items);
        let iyp = slice::from_raw_parts(iy_ptrs, n_items);
        let vp = if val_kind == 0 {
            &[]
        } else {
            slice::from_raw_parts(val_ptrs, n_items)
        };
        let l_arr = slice::from_raw_parts(lens, n_items);
        let sx_arr = slice::from_raw_parts(sx, n_items);
        let sy_arr = slice::from_raw_parts(sy, n_items);
        let sg_arr = slice::from_raw_parts(signs, n_items);
        let hi = h as i64;
        let wi = w as i64;
        for k in 0..n_items {
            let n = l_arr[k];
            if n == 0 {
                continue;
            }
            let px = ixp[k] as *const i32;
            let py = iyp[k] as *const i32;
            if px.is_null() || py.is_null() {
                return false;
            }
            let ix = slice::from_raw_parts(px, n);
            let iy = slice::from_raw_parts(py, n);
            let ox = sx_arr[k] - x0;
            let oy = sy_arr[k] - y0;
            let sg = sg_arr[k];
            match val_kind {
                0 => {
                    for j in 0..n {
                        let gx = (ix[j] as i64) + ox;
                        let gy = (iy[j] as i64) + oy;
                        if gx < 0 || gx >= wi || gy < 0 || gy >= hi {
                            return false;
                        }
                        out[(gy as usize) * w + (gx as usize)] += sg;
                    }
                }
                1 => {
                    let pv = vp[k] as *const i32;
                    if pv.is_null() {
                        return false;
                    }
                    let vals = slice::from_raw_parts(pv, n);
                    for j in 0..n {
                        let gx = (ix[j] as i64) + ox;
                        let gy = (iy[j] as i64) + oy;
                        if gx < 0 || gx >= wi || gy < 0 || gy >= hi {
                            return false;
                        }
                        out[(gy as usize) * w + (gx as usize)] += sg * (vals[j] as f64);
                    }
                }
                2 => {
                    let pv = vp[k] as *const f64;
                    if pv.is_null() {
                        return false;
                    }
                    let vals = slice::from_raw_parts(pv, n);
                    for j in 0..n {
                        let gx = (ix[j] as i64) + ox;
                        let gy = (iy[j] as i64) + oy;
                        if gx < 0 || gx >= wi || gy < 0 || gy >= hi {
                            return false;
                        }
                        out[(gy as usize) * w + (gx as usize)] += sg * vals[j];
                    }
                }
                _ => return false,
            }
        }
        true
    })
    .unwrap_or(false)
}

const RAY_MAX_DENSE: usize = 1 << 22;

enum RayVoxelsResult {
    Ok(usize, usize),
    NeedCapacity(usize, usize),
    Err,
}

fn ray_voxels(
    rxy: &[f32],
    h_arr: &[f32],
    tx: f64,
    ty: f64,
    cam_h: f64,
    res: f64,
    tol: f64,
    top: f64,
    zb: f64,
    ray_step_m: f64,
    ray_stop_m: f64,
    hits_out: &mut [i64],
    miss_out: &mut [i64],
) -> RayVoxelsResult {
    let n = h_arr.len();
    let Some(n2) = n.checked_mul(2) else {
        return RayVoxelsResult::Err;
    };
    if rxy.len() != n2
        || !(res.is_finite()
            && res > 0.0
            && zb.is_finite()
            && zb > 0.0
            && ray_step_m.is_finite()
            && ray_step_m > 0.0
            && ray_stop_m.is_finite()
            && tx.is_finite()
            && ty.is_finite()
            && cam_h.is_finite()
            && tol.is_finite()
            && top.is_finite())
    {
        return RayVoxelsResult::Err;
    }
    if n == 0 {
        return RayVoxelsResult::Ok(0, 0);
    }
    let hits_cap = hits_out.len() / 3;
    let miss_cap = miss_out.len() / 3;

    // 1. 计算 hits（h in (tol, top)），按 (ix, iy, iz) 升序去重（超大包围盒自动切排序去重）。
    let mut raw_hits: Vec<(i64, i64, i64)> = Vec::new();
    let mut h_lx = i64::MAX;
    let mut h_hx = i64::MIN;
    let mut h_ly = i64::MAX;
    let mut h_hy = i64::MIN;
    let mut h_lz = i64::MAX;
    let mut h_hz = i64::MIN;
    for i in 0..n {
        let hi = h_arr[i] as f64;
        if hi > tol && hi < top {
            let rx = rxy[2 * i] as f64;
            let ry = rxy[2 * i + 1] as f64;
            let ix = ((rx + tx) / res).floor() as i64;
            let iy = ((ry + ty) / res).floor() as i64;
            let iz = ((hi - tol) / zb).floor() as i64;
            h_lx = h_lx.min(ix);
            h_hx = h_hx.max(ix);
            h_ly = h_ly.min(iy);
            h_hy = h_hy.max(iy);
            h_lz = h_lz.min(iz);
            h_hz = h_hz.max(iz);
            raw_hits.push((ix, iy, iz));
        }
    }
    let mut hits: Vec<(i64, i64, i64)> = Vec::new();
    if !raw_hits.is_empty() {
        let dense_dims = (|| -> Option<(usize, usize, usize)> {
            let sx = usize::try_from(h_hx.checked_sub(h_lx)?.checked_add(1)?).ok()?;
            let sy = usize::try_from(h_hy.checked_sub(h_ly)?.checked_add(1)?).ok()?;
            let sz = usize::try_from(h_hz.checked_sub(h_lz)?.checked_add(1)?).ok()?;
            let size = sx.checked_mul(sy)?.checked_mul(sz)?;
            (size <= RAY_MAX_DENSE).then_some((sy, sz, size))
        })();
        if let Some((sy, sz, size)) = dense_dims {
            let mut seen = vec![0u8; size];
            for &(ix, iy, iz) in &raw_hits {
                let key = (((ix - h_lx) as usize) * sy + ((iy - h_ly) as usize)) * sz
                    + ((iz - h_lz) as usize);
                seen[key] = 1;
            }
            for (flat, &v) in seen.iter().enumerate() {
                if v != 0 {
                    let q_xy = flat / sz;
                    let rz = (flat % sz) as i64;
                    let qx = (q_xy / sy) as i64;
                    let ry = (q_xy % sy) as i64;
                    hits.push((qx + h_lx, ry + h_ly, rz + h_lz));
                }
            }
        } else {
            raw_hits.sort_unstable();
            raw_hits.dedup();
            hits = raw_hits;
        }
    }

    // 2. 端点按 10 cm 量化并按 (qx, qy, qz) 升序取首次出现下标（超大包围盒自动切排序去重）。
    let mut raw_ep: Vec<(f64, f64, f64, i64, i64, i64)> = Vec::new();
    let mut q_lx = i64::MAX;
    let mut q_hx = i64::MIN;
    let mut q_ly = i64::MAX;
    let mut q_hy = i64::MIN;
    let mut q_lz = i64::MAX;
    let mut q_hz = i64::MIN;
    for i in 0..n {
        let hi = h_arr[i] as f64;
        if hi >= -tol && hi < top {
            let rx = rxy[2 * i] as f64;
            let ry = rxy[2 * i + 1] as f64;
            let qx = (rx / 0.1).floor() as i64;
            let qy = (ry / 0.1).floor() as i64;
            let qz = (hi / 0.1).floor() as i64;
            q_lx = q_lx.min(qx);
            q_hx = q_hx.max(qx);
            q_ly = q_ly.min(qy);
            q_hy = q_hy.max(qy);
            q_lz = q_lz.min(qz);
            q_hz = q_hz.max(qz);
            raw_ep.push((rx, ry, hi, qx, qy, qz));
        }
    }
    let write_hits = |hits: &[(i64, i64, i64)], hits_out: &mut [i64]| {
        for (k, &(ix, iy, iz)) in hits.iter().enumerate() {
            hits_out[3 * k] = ix;
            hits_out[3 * k + 1] = iy;
            hits_out[3 * k + 2] = iz;
        }
    };
    if raw_ep.is_empty() {
        if hits.len() > hits_cap {
            return RayVoxelsResult::NeedCapacity(hits.len(), 0);
        }
        write_hits(&hits, hits_out);
        return RayVoxelsResult::Ok(hits.len(), 0);
    }

    let mut eps: Vec<(f64, f64, f64, f64, i64)> = Vec::with_capacity(raw_ep.len().min(4096));
    let mut min_ex = 0.0_f64;
    let mut max_ex = 0.0_f64;
    let mut min_ey = 0.0_f64;
    let mut max_ey = 0.0_f64;
    let mut any_steps = false;
    let mut push_ep = |idx: usize| {
        let (ex, ey, eh, _, _, _) = raw_ep[idx];
        let r = ex.hypot(ey);
        let ns = ((r - ray_stop_m) / ray_step_m).floor() as i64;
        if ns > 0 {
            any_steps = true;
            min_ex = min_ex.min(ex);
            max_ex = max_ex.max(ex);
            min_ey = min_ey.min(ey);
            max_ey = max_ey.max(ey);
            eps.push((ex, ey, eh, r, ns));
        }
    };

    let q_dense = (|| -> Option<(usize, usize, usize)> {
        let sx = usize::try_from(q_hx.checked_sub(q_lx)?.checked_add(1)?).ok()?;
        let sy = usize::try_from(q_hy.checked_sub(q_ly)?.checked_add(1)?).ok()?;
        let sz = usize::try_from(q_hz.checked_sub(q_lz)?.checked_add(1)?).ok()?;
        let size = sx.checked_mul(sy)?.checked_mul(sz)?;
        (size <= RAY_MAX_DENSE).then_some((sy, sz, size))
    })();
    if let Some((q_sy, q_sz, q_size)) = q_dense {
        let mut pos = vec![0u32; q_size];
        for (idx, &(_rx, _ry, _hi, qx, qy, qz)) in raw_ep.iter().enumerate() {
            let key = (((qx - q_lx) as usize) * q_sy + ((qy - q_ly) as usize)) * q_sz
                + ((qz - q_lz) as usize);
            if pos[key] == 0 {
                pos[key] = (idx + 1) as u32;
            }
        }
        for &p in &pos {
            if p != 0 {
                push_ep((p - 1) as usize);
            }
        }
    } else {
        let mut keyed: Vec<((i64, i64, i64), usize)> = raw_ep
            .iter()
            .enumerate()
            .map(|(i, &(_, _, _, qx, qy, qz))| ((qx, qy, qz), i))
            .collect();
        keyed.sort_unstable();
        let mut prev_k: Option<(i64, i64, i64)> = None;
        for (k_ep, idx) in keyed {
            if prev_k != Some(k_ep) {
                prev_k = Some(k_ep);
                push_ep(idx);
            }
        }
    }

    if !any_steps {
        if hits.len() > hits_cap {
            return RayVoxelsResult::NeedCapacity(hits.len(), 0);
        }
        write_hits(&hits, hits_out);
        return RayVoxelsResult::Ok(hits.len(), 0);
    }

    // 3. 收集 miss 并扣掉 hits：优先 L2 稠密掩码，超大稀疏包围盒自动走排序去重 + 归并差集。
    let m_lx = ((min_ex + tx) / res).floor() as i64 - 1;
    let m_hx = ((max_ex + tx) / res).floor() as i64 + 1;
    let m_ly = ((min_ey + ty) / res).floor() as i64 - 1;
    let m_hy = ((max_ey + ty) / res).floor() as i64 + 1;
    let m_lz = 0_i64;
    let m_hz = ((top - tol) / zb).floor() as i64 + 1;
    if m_hz < m_lz {
        if hits.len() > hits_cap {
            return RayVoxelsResult::NeedCapacity(hits.len(), 0);
        }
        write_hits(&hits, hits_out);
        return RayVoxelsResult::Ok(hits.len(), 0);
    }
    let m_dense = (|| -> Option<(usize, usize, usize)> {
        let sx = usize::try_from(m_hx.checked_sub(m_lx)?.checked_add(1)?).ok()?;
        let sy = usize::try_from(m_hy.checked_sub(m_ly)?.checked_add(1)?).ok()?;
        let sz = usize::try_from(m_hz.checked_sub(m_lz)?.checked_add(1)?).ok()?;
        let size = sx.checked_mul(sy)?.checked_mul(sz)?;
        (size <= RAY_MAX_DENSE).then_some((sy, sz, size))
    })();

    let mut miss_vec: Vec<(i64, i64, i64)> = Vec::new();
    if let Some((m_sy, m_sz, m_size)) = m_dense {
        let mut seen = vec![0u8; m_size];
        let mut in_bounds = true;
        'outer: for &(ex, ey, eh, r, ns) in &eps {
            let dh = eh - cam_h;
            for j in 1..=ns {
                let f = (j as f64) * ray_step_m / r;
                let sh = cam_h + f * dh;
                if sh > tol && sh < top {
                    let mix = ((ex * f + tx) / res).floor() as i64;
                    let miy = ((ey * f + ty) / res).floor() as i64;
                    let miz = ((sh - tol) / zb).floor() as i64;
                    if mix < m_lx || mix > m_hx || miy < m_ly || miy > m_hy || miz < m_lz || miz > m_hz {
                        in_bounds = false;
                        break 'outer;
                    }
                    let key = (((mix - m_lx) as usize) * m_sy + ((miy - m_ly) as usize)) * m_sz
                        + ((miz - m_lz) as usize);
                    seen[key] = 1;
                }
            }
        }
        if in_bounds {
            for &(hx_, hy_, hz_) in &hits {
                if hx_ >= m_lx && hx_ <= m_hx && hy_ >= m_ly && hy_ <= m_hy && hz_ >= m_lz && hz_ <= m_hz {
                    let key = (((hx_ - m_lx) as usize) * m_sy + ((hy_ - m_ly) as usize)) * m_sz
                        + ((hz_ - m_lz) as usize);
                    seen[key] = 0;
                }
            }
            let n_miss: usize = seen.iter().map(|&v| v as usize).sum();
            if hits.len() > hits_cap || n_miss > miss_cap {
                return RayVoxelsResult::NeedCapacity(hits.len(), n_miss);
            }
            write_hits(&hits, hits_out);
            let mut dst = 0usize;
            for (flat, &v) in seen.iter().enumerate() {
                if v != 0 {
                    let q_xy = flat / m_sz;
                    let rz = (flat % m_sz) as i64;
                    let qx = (q_xy / m_sy) as i64;
                    let ry = (q_xy % m_sy) as i64;
                    miss_out[3 * dst] = qx + m_lx;
                    miss_out[3 * dst + 1] = ry + m_ly;
                    miss_out[3 * dst + 2] = rz + m_lz;
                    dst += 1;
                }
            }
            return RayVoxelsResult::Ok(hits.len(), n_miss);
        }
    }

    for &(ex, ey, eh, r, ns) in &eps {
        let dh = eh - cam_h;
        for j in 1..=ns {
            let f = (j as f64) * ray_step_m / r;
            let sh = cam_h + f * dh;
            if sh > tol && sh < top {
                let mix = ((ex * f + tx) / res).floor() as i64;
                let miy = ((ey * f + ty) / res).floor() as i64;
                let miz = ((sh - tol) / zb).floor() as i64;
                miss_vec.push((mix, miy, miz));
            }
        }
    }
    miss_vec.sort_unstable();
    miss_vec.dedup();
    if !hits.is_empty() && !miss_vec.is_empty() {
        // hits 与 miss_vec 均已按 (ix, iy, iz) 严格升序，线性归并扣掉 hits。
        let mut hi = 0usize;
        miss_vec.retain(|m| {
            while hi < hits.len() && hits[hi] < *m {
                hi += 1;
            }
            !(hi < hits.len() && hits[hi] == *m)
        });
    }
    if hits.len() > hits_cap || miss_vec.len() > miss_cap {
        return RayVoxelsResult::NeedCapacity(hits.len(), miss_vec.len());
    }
    write_hits(&hits, hits_out);
    for (k, &(ix, iy, iz)) in miss_vec.iter().enumerate() {
        miss_out[3 * k] = ix;
        miss_out[3 * k + 1] = iy;
        miss_out[3 * k + 2] = iz;
    }
    RayVoxelsResult::Ok(hits.len(), miss_vec.len())
}

/// 关键帧射线体素化（完整支持稀疏超大包围盒与动态容量协商，释放 GIL）。
/// 若输出缓冲不足，会将所需长度写入 `n_hits_out` / `n_miss_out` 并返回 false，供调用方按精确容量重试。
///
/// # Safety
/// `rxy` 长度 `2*n`，`h` 长度 `n`，`hits_out` 长度 `3*hits_cap`，`miss_out` 长度 `3*miss_cap`。
#[no_mangle]
pub unsafe extern "C" fn nav_ray_voxels_v1(
    rxy: *const f32,
    h: *const f32,
    n: usize,
    tx: f64,
    ty: f64,
    cam_h: f64,
    res: f64,
    tol: f64,
    top: f64,
    zb: f64,
    ray_step_m: f64,
    ray_stop_m: f64,
    hits_out: *mut i64,
    hits_cap: usize,
    miss_out: *mut i64,
    miss_cap: usize,
    n_hits_out: *mut usize,
    n_miss_out: *mut usize,
) -> bool {
    if n_hits_out.is_null() || n_miss_out.is_null() {
        return false;
    }
    *n_hits_out = 0;
    *n_miss_out = 0;
    if n == 0 {
        return true;
    }
    if rxy.is_null() || h.is_null() || (hits_cap > 0 && hits_out.is_null()) || (miss_cap > 0 && miss_out.is_null()) {
        return false;
    }
    std::panic::catch_unwind(|| {
        match ray_voxels(
            slice::from_raw_parts(rxy, n * 2),
            slice::from_raw_parts(h, n),
            tx,
            ty,
            cam_h,
            res,
            tol,
            top,
            zb,
            ray_step_m,
            ray_stop_m,
            if hits_cap == 0 { &mut [] } else { slice::from_raw_parts_mut(hits_out, hits_cap * 3) },
            if miss_cap == 0 { &mut [] } else { slice::from_raw_parts_mut(miss_out, miss_cap * 3) },
        ) {
            RayVoxelsResult::Ok(nh, nm) => {
                *n_hits_out = nh;
                *n_miss_out = nm;
                true
            }
            RayVoxelsResult::NeedCapacity(nh, nm) => {
                *n_hits_out = nh;
                *n_miss_out = nm;
                false
            }
            RayVoxelsResult::Err => false,
        }
    })
    .unwrap_or(false)
}

#[inline(always)]
fn bow_transform_inner(
    des: &[u8],
    n: usize,
    levels_u64: &[u64],
    level_offsets: &[usize],
    branching: usize,
    out_words: &mut [i64],
) -> bool {
    if branching == 0
        || level_offsets.is_empty()
        || des.len() != n.saturating_mul(32)
        || out_words.len() != n
    {
        return false;
    }
    let depth = level_offsets.len();
    for i in 0..n {
        let base_d = i * 32;
        let a0 = u64::from_ne_bytes(des[base_d..base_d + 8].try_into().unwrap());
        let a1 = u64::from_ne_bytes(des[base_d + 8..base_d + 16].try_into().unwrap());
        let a2 = u64::from_ne_bytes(des[base_d + 16..base_d + 24].try_into().unwrap());
        let a3 = u64::from_ne_bytes(des[base_d + 24..base_d + 32].try_into().unwrap());
        let mut node = 0usize;
        for l in 0..depth {
            let Some(stride) = node.checked_mul(branching).and_then(|v| v.checked_mul(4)) else {
                return false;
            };
            let Some(off) = level_offsets[l].checked_add(stride) else {
                return false;
            };
            let Some(end) = off.checked_add(branching * 4) else {
                return false;
            };
            if end > levels_u64.len() {
                return false;
            }
            let mut best_b = 0usize;
            let mut best_d = u32::MAX;
            for (b, chunk) in levels_u64[off..end].chunks_exact(4).enumerate() {
                let d = (a0 ^ chunk[0]).count_ones()
                    + (a1 ^ chunk[1]).count_ones()
                    + (a2 ^ chunk[2]).count_ones()
                    + (a3 ^ chunk[3]).count_ones();
                if d < best_d {
                    best_d = d;
                    best_b = b;
                }
            }
            node = node * branching + best_b;
        }
        out_words[i] = node as i64;
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "popcnt")]
unsafe fn bow_transform_popcnt(
    des: &[u8],
    n: usize,
    levels_u64: &[u64],
    level_offsets: &[usize],
    branching: usize,
    out_words: &mut [i64],
) -> bool {
    bow_transform_inner(des, n, levels_u64, level_offsets, branching, out_words)
}

fn bow_transform(
    des: &[u8],
    n: usize,
    levels_u64: &[u64],
    level_offsets: &[usize],
    branching: usize,
    out_words: &mut [i64],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("popcnt") {
        // SAFETY: 运行期已检测 CPU 支持 POPCNT 指令。
        return unsafe {
            bow_transform_popcnt(des, n, levels_u64, level_offsets, branching, out_words)
        };
    }
    bow_transform_inner(des, n, levels_u64, level_offsets, branching, out_words)
}

/// 词袋树硬件 popcount 量化（替代 NumPy 64 KB 查表，释放 GIL）。
///
/// # Safety
/// `des` 长度 `n*32`，`levels_u64` 长度 `levels_len`，`level_offsets` 长度 `depth`，`out_words` 长度 `n`。
#[no_mangle]
pub unsafe extern "C" fn nav_bow_transform_v1(
    des: *const u8,
    n: usize,
    levels_u64: *const u64,
    levels_len: usize,
    level_offsets: *const usize,
    depth: usize,
    branching: usize,
    out_words: *mut i64,
) -> bool {
    if n == 0 {
        return true;
    }
    if des.is_null()
        || levels_u64.is_null()
        || level_offsets.is_null()
        || out_words.is_null()
        || depth == 0
        || branching == 0
    {
        return false;
    }
    std::panic::catch_unwind(|| {
        bow_transform(
            slice::from_raw_parts(des, n * 32),
            n,
            slice::from_raw_parts(levels_u64, levels_len),
            slice::from_raw_parts(level_offsets, depth),
            branching,
            slice::from_raw_parts_mut(out_words, n),
        )
    })
    .unwrap_or(false)
}

#[inline(always)]
fn hamming_u64x4(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
}

#[inline(always)]
fn match_mutual_32_inner(
    q4: &[[u64; 4]],
    t4: &[[u64; 4]],
    ratio: f64,
    min_matches: usize,
    fwd_t: &mut [i32],
    train_seen: &mut [bool],
    uniq_t: &mut Vec<usize>,
    mutual_t: &mut [i32],
) -> bool {
    let mut fwd_count = 0usize;
    for (q, qa) in q4.iter().enumerate() {
        let mut d1 = u32::MAX;
        let mut d2 = u32::MAX;
        let mut best_t = 0usize;
        for (t, tb) in t4.iter().enumerate() {
            let d = hamming_u64x4(qa, tb);
            if d < d1 {
                d2 = d1;
                d1 = d;
                best_t = t;
            } else if d < d2 {
                d2 = d;
            }
        }
        if (d1 as f64) < ratio * (d2 as f64) {
            fwd_t[q] = best_t as i32;
            fwd_count += 1;
            if !train_seen[best_t] {
                train_seen[best_t] = true;
                uniq_t.push(best_t);
            }
        }
    }
    if fwd_count == 0 || (min_matches > 0 && fwd_count < min_matches) {
        return false;
    }
    for &t in uniq_t.iter() {
        let ta = &t4[t];
        let mut d1 = u32::MAX;
        let mut d2 = u32::MAX;
        let mut best_q = 0usize;
        for (q, qb) in q4.iter().enumerate() {
            let d = hamming_u64x4(ta, qb);
            if d < d1 {
                d2 = d1;
                d1 = d;
                best_q = q;
            } else if d < d2 {
                d2 = d;
            }
        }
        if (d1 as f64) < ratio * (d2 as f64) && fwd_t[best_q] == t as i32 {
            mutual_t[best_q] = t as i32;
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "popcnt")]
unsafe fn match_mutual_32_popcnt(
    q4: &[[u64; 4]],
    t4: &[[u64; 4]],
    ratio: f64,
    min_matches: usize,
    fwd_t: &mut [i32],
    train_seen: &mut [bool],
    uniq_t: &mut Vec<usize>,
    mutual_t: &mut [i32],
) -> bool {
    match_mutual_32_inner(q4, t4, ratio, min_matches, fwd_t, train_seen, uniq_t, mutual_t)
}

#[inline]
fn hamming_bytes(a: &[u8], b: &[u8]) -> u32 {
    let mut s = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x ^ y).count_ones();
    }
    s
}

fn pack_u64x4(raw: &[u8], n: usize) -> Vec<[u64; 4]> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = i * 32;
        out.push([
            u64::from_ne_bytes(raw[b..b + 8].try_into().unwrap()),
            u64::from_ne_bytes(raw[b + 8..b + 16].try_into().unwrap()),
            u64::from_ne_bytes(raw[b + 16..b + 24].try_into().unwrap()),
            u64::from_ne_bytes(raw[b + 24..b + 32].try_into().unwrap()),
        ]);
    }
    out
}

fn match_mutual(
    query: &[u8],
    nq: usize,
    train: &[u8],
    nt: usize,
    des_bytes: usize,
    ratio: f64,
    min_matches: usize,
    out_q: &mut [i32],
    out_t: &mut [i32],
) -> Option<usize> {
    if !ratio.is_finite() || ratio <= 0.0 || des_bytes == 0 {
        return None;
    }
    if query.len() != nq.checked_mul(des_bytes)? || train.len() != nt.checked_mul(des_bytes)? {
        return None;
    }
    if nq < 2 || nt < 2 {
        return Some(0);
    }
    let max_pairs = nq.min(nt);
    if out_q.len() < max_pairs || out_t.len() < max_pairs {
        return None;
    }
    let mut fwd_t = vec![-1_i32; nq];
    let mut train_seen = vec![false; nt];
    let mut uniq_t: Vec<usize> = Vec::with_capacity(max_pairs);
    let mut mutual_t = vec![-1_i32; nq];

    if des_bytes == 32 {
        let q4 = pack_u64x4(query, nq);
        let t4 = pack_u64x4(train, nt);
        let has_any = {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("popcnt") {
                    // SAFETY: 运行期已检测 CPU 支持 POPCNT 指令。
                    unsafe {
                        match_mutual_32_popcnt(
                            &q4, &t4, ratio, min_matches,
                            &mut fwd_t, &mut train_seen, &mut uniq_t, &mut mutual_t,
                        )
                    }
                } else {
                    match_mutual_32_inner(
                        &q4, &t4, ratio, min_matches,
                        &mut fwd_t, &mut train_seen, &mut uniq_t, &mut mutual_t,
                    )
                }
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                match_mutual_32_inner(
                    &q4, &t4, ratio, min_matches,
                    &mut fwd_t, &mut train_seen, &mut uniq_t, &mut mutual_t,
                )
            }
        };
        if !has_any {
            return Some(0);
        }
    } else {
        let mut fwd_count = 0usize;
        for q in 0..nq {
            let qa = &query[q * des_bytes..(q + 1) * des_bytes];
            let mut d1 = u32::MAX;
            let mut d2 = u32::MAX;
            let mut best_t = 0usize;
            for t in 0..nt {
                let tb = &train[t * des_bytes..(t + 1) * des_bytes];
                let d = hamming_bytes(qa, tb);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    best_t = t;
                } else if d < d2 {
                    d2 = d;
                }
            }
            if (d1 as f64) < ratio * (d2 as f64) {
                fwd_t[q] = best_t as i32;
                fwd_count += 1;
                if !train_seen[best_t] {
                    train_seen[best_t] = true;
                    uniq_t.push(best_t);
                }
            }
        }
        if fwd_count == 0 || (min_matches > 0 && fwd_count < min_matches) {
            return Some(0);
        }
        for &t in &uniq_t {
            let ta = &train[t * des_bytes..(t + 1) * des_bytes];
            let mut d1 = u32::MAX;
            let mut d2 = u32::MAX;
            let mut best_q = 0usize;
            for q in 0..nq {
                let qb = &query[q * des_bytes..(q + 1) * des_bytes];
                let d = hamming_bytes(ta, qb);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    best_q = q;
                } else if d < d2 {
                    d2 = d;
                }
            }
            if (d1 as f64) < ratio * (d2 as f64) && fwd_t[best_q] == t as i32 {
                mutual_t[best_q] = t as i32;
            }
        }
    }

    let mut cnt = 0usize;
    for q in 0..nq {
        let t = mutual_t[q];
        if t >= 0 {
            out_q[cnt] = q as i32;
            out_t[cnt] = t;
            cnt += 1;
        }
    }
    Some(cnt)
}

/// 双向二进制描述子汉明距离比率互匹配（前向早退 + 子集反向，免 cv2.DMatch 对象与 GIL）。
///
/// # Safety
/// `query` 长度 `nq*des_bytes`，`train` 长度 `nt*des_bytes`，`out_q`/`out_t` 长度 `out_cap`，`out_len` 有效。
#[no_mangle]
pub unsafe extern "C" fn nav_match_mutual_v1(
    query: *const u8,
    nq: usize,
    train: *const u8,
    nt: usize,
    des_bytes: usize,
    ratio: f64,
    min_matches: usize,
    out_q: *mut i32,
    out_t: *mut i32,
    out_cap: usize,
    out_len: *mut usize,
) -> bool {
    if out_len.is_null() {
        return false;
    }
    *out_len = 0;
    if nq < 2 || nt < 2 {
        return ratio.is_finite() && ratio > 0.0 && des_bytes > 0;
    }
    let (Some(q_bytes), Some(t_bytes)) = (nq.checked_mul(des_bytes), nt.checked_mul(des_bytes))
    else {
        return false;
    };
    if query.is_null() || train.is_null() || out_q.is_null() || out_t.is_null() {
        return false;
    }
    std::panic::catch_unwind(|| {
        let Some(cnt) = match_mutual(
            slice::from_raw_parts(query, q_bytes),
            nq,
            slice::from_raw_parts(train, t_bytes),
            nt,
            des_bytes,
            ratio,
            min_matches,
            slice::from_raw_parts_mut(out_q, out_cap),
            slice::from_raw_parts_mut(out_t, out_cap),
        ) else {
            return false;
        };
        *out_len = cnt;
        true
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

    #[test]
    fn grid_geodesic_and_target_dijkstra() {
        let mask = [1u8; 9];
        let mut dist = [0.0f32; 9];
        assert!(grid_geodesic(&mask, 3, 3, 0, 0, &mut dist));
        assert!((dist[8] - (2.0 * SQRT_2) as f32).abs() < 1e-6);

        let mut cost = [1.0f64; 9];
        cost[4] = f64::INFINITY;
        let mut pr = [0i32; 9];
        let mut pc = [0i32; 9];
        let plen = grid_dijkstra_target(&cost, 3, 3, 0, 0, 2, 2, &mut pr, &mut pc).unwrap();
        assert_eq!(plen, 4);
        assert_eq!((pr[0], pc[0]), (0, 0));
        assert_eq!((pr[plen - 1], pc[plen - 1]), (2, 2));
    }

    #[test]
    fn ray_veto_and_bow_transform() {
        let acc_o = [1.0, 5.0, 5.0];
        let hit = [0, 1, 2, 0, 0, 1];
        let mis = [0, 2, 0, 0, 0, 5];
        let mut veto = [0u8; 3];
        assert!(ray_veto(&acc_o, &hit, &mis, None, 2, 3, 2.5, 1.0, 3.0, &mut veto));
        assert_eq!(veto, [0, 1, 0]);

        let des = [0u8; 32];
        let mut levels = [u64::MAX; 8];
        levels[4..8].fill(0);
        let mut words = [-1i64; 1];
        assert!(bow_transform(&des, 1, &levels, &[0], 2, &mut words));
        assert_eq!(words[0], 1);
    }

    #[test]
    fn ray_voxels_sparse_and_need_capacity() {
        // 超过 RAY_MAX_DENSE 的超大稀疏跨度 + 故意给小 miss_cap 触发 NeedCapacity。
        let rxy = [1.0f32, 0.0, 500.0, 500.0];
        let h = [0.5f32, 0.5];
        let mut hits_out = [0i64; 6];
        let mut miss_out = [0i64; 6]; // cap = 2，故意小于 miss 数
        match ray_voxels(
            &rxy, &h, 0.0, 0.0, 1.73, 0.1, 0.3, 2.0, 0.1, 0.1, 0.2,
            &mut hits_out, &mut miss_out,
        ) {
            RayVoxelsResult::NeedCapacity(nh, nm) => {
                assert_eq!(nh, 2);
                assert!(nm > 2);
                let mut miss_big = vec![0i64; nm * 3];
                match ray_voxels(
                    &rxy, &h, 0.0, 0.0, 1.73, 0.1, 0.3, 2.0, 0.1, 0.1, 0.2,
                    &mut hits_out, &mut miss_big,
                ) {
                    RayVoxelsResult::Ok(nh2, nm2) => {
                        assert_eq!((nh2, nm2), (nh, nm));
                    }
                    _ => panic!("expected Ok on exact-capacity retry"),
                }
            }
            _ => panic!("expected NeedCapacity for small miss_cap"),
        }
    }

    #[test]
    fn frontier_erode_argmin_and_free_mask() {
        // 3x3 网格，(0,2) 与 (1,1) 同为最小值 2.0；即使核偏移乱序也须取字典序最小 (0,2)
        // (0,0) 值更小但不是 FREE(1)，必须跳过；(0,1) 为 +inf 也必须跳过。
        let geo = [
            0.5f32, f32::INFINITY, 2.0,
            3.0,    2.0,           4.0,
            5.0,    6.0,           7.0,
        ];
        let grid = [
            0u8, 1, 1,
            1,   1, 1,
            1,   1, 1,
        ];
        let er = [1i32, 2];
        let ec = [1i32, 2];
        // 故意倒序传核偏移，验证 argmin 字典序稳定
        let kr = [0i32, -1, -1, -1];
        let kc = [0i32,  1,  0, -1];
        let mut out_min = [0.0f32; 2];
        let mut out_r = [-9i32; 2];
        let mut out_c = [-9i32; 2];
        assert!(frontier_erode(
            &geo, Some(&grid), 1, 3, 3, &er, &ec, &kr, &kc, f32::MAX,
            &mut out_min, &mut out_r, &mut out_c,
        ));
        assert_eq!(out_min[0], 2.0);
        assert_eq!((out_r[0], out_c[0]), (0, 2));
        assert_eq!(out_min[1], 2.0);
        assert_eq!((out_r[1], out_c[1]), (1, 1));
    }

    #[test]
    fn match_mutual_ratio_tie_and_early_exit() {
        // 3 个 32B 描述子：q0==t1，q1==t0，q2 与 t2/t3 距离打平（应被 ratio<1 淘汰）。
        let mut q = vec![0u8; 3 * 32];
        let mut t = vec![0u8; 4 * 32];
        q[0..32].fill(0x00);
        q[32..64].fill(0xFF);
        q[64..96].fill(0xAA);
        t[0..32].fill(0xFF);      // 匹配 q1
        t[32..64].fill(0x00);     // 匹配 q0
        t[64..96].fill(0xAA);     // 与 t3 重复，打平淘汰 q2
        t[96..128].fill(0xAA);
        let mut oq = [0i32; 3];
        let mut ot = [0i32; 3];
        let n = match_mutual(&q, 3, &t, 4, 32, 0.8, 0, &mut oq, &mut ot).unwrap();
        assert_eq!(n, 2);
        assert_eq!(&oq[..n], &[0, 1]);
        assert_eq!(&ot[..n], &[1, 0]);
        // 前向早退
        let n_early = match_mutual(&q, 3, &t, 4, 32, 0.8, 3, &mut oq, &mut ot).unwrap();
        assert_eq!(n_early, 0);
        // 非 32B 通用路径
        let mut q8 = [0x00u8; 2 * 8];
        q8[8..16].fill(0xFF);
        let mut t8 = [0xFFu8; 2 * 8];
        t8[8..16].fill(0x00);
        let mut oq2 = [0i32; 2];
        let mut ot2 = [0i32; 2];
        let n2 = match_mutual(&q8, 2, &t8, 2, 8, 0.8, 0, &mut oq2, &mut ot2).unwrap();
        assert_eq!(n2, 2);
        assert_eq!((oq2[0], ot2[0]), (0, 1));
        assert_eq!((oq2[1], ot2[1]), (1, 0));
    }
}
