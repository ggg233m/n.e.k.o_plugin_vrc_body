//! ARDY 的可选批处理内核。只借用调用方的缓冲区，不保存任何帧或会话状态。
use serde::Deserialize;
use serde_json::value::RawValue;
use std::{array, panic::catch_unwind, slice};

type V = [f64; 3];
type M = [V; 3];
type Q = [f64; 4];
type Rotations = [M; 27];
type Devices = [[f64; 7]; 6];

#[derive(Deserialize)]
struct Response<'a> {
    #[serde(borrow)]
    pose: Pose<'a>,
}

#[derive(Deserialize)]
struct Pose<'a> {
    #[serde(borrow)]
    local_rot_mats: &'a RawValue,
}

// 只提取占绝大多数的旋转矩阵，剩余 JSON 由原客户端解析，保留未知字段和整数精度。
fn rotations(raw: &[u8]) -> Option<(usize, usize, Vec<Rotations>)> {
    let resp: Response = serde_json::from_slice(raw).ok()?;
    let data = resp.pose.local_rot_mats.get();
    let start = (data.as_ptr() as usize).checked_sub(raw.as_ptr() as usize)?;
    let end = start.checked_add(data.len())?;
    if end > raw.len() {
        return None;
    }
    Some((start, end, serde_json::from_str(data).ok()?))
}

/// # Safety
/// raw 可读 len 字节，out 可写 capacity 帧，info 可写三个 usize。各缓冲区须独立且对齐。
#[no_mangle]
pub unsafe extern "C" fn ardy_rotations_v1(
    raw: *const u8,
    len: usize,
    out: *mut Rotations,
    capacity: usize,
    info: *mut [usize; 3],
) -> bool {
    catch_unwind(|| {
        let Some((start, end, frames)) = rotations(slice::from_raw_parts(raw, len)) else {
            return false;
        };
        if frames.is_empty() || frames.len() > capacity {
            return false;
        }
        frames.as_ptr().copy_to_nonoverlapping(out, frames.len());
        *info = [start, end, frames.len()];
        true
    })
    .unwrap_or(false)
}

fn unit(q: Q) -> Q {
    let norm_sq = q.iter().map(|x| x * x).sum::<f64>();
    if !norm_sq.is_finite() || norm_sq < 1e-12 {
        return [f64::NAN; 4];
    }
    let f = 1.0 / norm_sq.sqrt();
    q.map(|v| v * f)
}

// 与 Python 的 rotmat_to_quat_xyzw 保持同一分支顺序和半球约定。
fn quat(m: M) -> Q {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let tr = a + e + i;
    let s = |x: f64| x.max(1e-12).sqrt() * 2.;
    let q = if tr > 0. {
        let t = s(tr + 1.);
        [(h - f) / t, (c - g) / t, (d - b) / t, t * 0.25]
    } else if a > e && a > i {
        let t = s(1. + a - e - i);
        [t * 0.25, (b + d) / t, (c + g) / t, (h - f) / t]
    } else if e > i {
        let t = s(1. + e - a - i);
        [(b + d) / t, t * 0.25, (f + h) / t, (c - g) / t]
    } else {
        let t = s(1. + i - a - e);
        [(c + g) / t, (f + h) / t, t * 0.25, (d - b) / t]
    };
    unit(if q[3] < 0. { q.map(|x| -x) } else { q })
}

fn multiply([x, y, z, w]: Q, [a, b, c, d]: Q) -> Q {
    unit([
        w * a + x * d + y * c - z * b,
        w * b - x * c + y * d + z * a,
        w * c + x * b - y * a + z * d,
        w * d - x * a - y * b - z * c,
    ])
}

fn rotate(m: M, v: V) -> V {
    m.map(|[x, y, z]| x * v[0] + y * v[1] + z * v[2])
}

fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

// 质量检查只需要世界坐标的 Y 分量。保持逐项乘加顺序，避免阈值附近发生改判。
fn chain_height(frame: &Rotations, mut y: f64, first: usize, offsets: &[V]) -> (f64, f64) {
    let mut row = frame[0][1];
    let mut deviation = 0.0_f64;
    for (j, &[ox, oy, oz]) in offsets.iter().enumerate() {
        let [x, u, z] = row;
        y += x * ox + u * oy + z * oz;
        let m = frame[first + j];
        for d in [
            m[0][0] - 1.,
            m[1][1] - 1.,
            m[2][2] - 1.,
            m[0][1],
            m[0][2],
            m[1][2],
        ] {
            deviation = deviation.max(d.abs());
        }
        row = array::from_fn(|i| x * m[0][i] + u * m[1][i] + z * m[2][i]);
    }
    (y, deviation)
}

/// # Safety
/// rotations、root_y、out 分别含 n 帧，offsets 含 count 个向量，各缓冲区对齐且互不重叠。
#[no_mangle]
pub unsafe extern "C" fn ardy_heights_v1(
    n: usize,
    rotations: *const Rotations,
    root_y: *const f64,
    first: usize,
    count: usize,
    offsets: *const V,
    out: *mut f64,
) -> f64 {
    if first >= 27 || count == 0 || count > 27 - first {
        return -1.0;
    }
    let offsets = slice::from_raw_parts(offsets, count);
    let mut deviation = 0.0_f64;
    for t in 0..n {
        let (height, delta) = chain_height(&*rotations.add(t), *root_y.add(t), first, offsets);
        if !height.is_finite() || !delta.is_finite() {
            return -1.0;
        }
        out.add(t).write(height);
        deviation = deviation.max(delta);
    }
    deviation
}

struct Calibration<'a> {
    // 顺序为头、左右手、髋、左右脚、左右肩。
    joints: &'a [usize; 8],
    // 左右掌心、髋和左右脚的安装偏移，后面三项已按身高缩放。
    offsets: &'a [V; 5],
    grip: &'a [Q; 2],
    scale: f64,
    reach: f64,
    drop: f64,
    lift: f64,
}

impl Calibration<'_> {
    fn project(
        &self,
        rotations: &Rotations,
        joints: &[V; 27],
        [angle, x, y, z]: [f64; 4],
        support: &[V; 2],
    ) -> (Devices, M) {
        let (s, c) = angle.sin_cos();
        let align = [[-c, 0., s], [0., 1., 0.], [-s, 0., -c]];
        let mut head = [[0.; 3]; 3];
        let devices = array::from_fn(|k| {
            let joint = self.joints[k];
            let mut p = joints[joint];
            let r = rotations[joint];
            match k {
                1 | 2 => {
                    let shoulder = joints[self.joints[k + 5]];
                    let palm = add(p, rotate(r, self.offsets[k - 1]));
                    p = add(shoulder, sub(palm, shoulder).map(|v| v * self.reach));
                }
                4 | 5 => p = add(p, support[k - 4]),
                _ => {}
            }
            let mut pos = rotate(align, sub(p, [x, y, z])).map(|v| v * self.scale);
            // 右乘 R_180_Y 等价于取反第 0、2 列。
            let delta: M = array::from_fn(|i| {
                array::from_fn(|j| {
                    let v = align[i][0] * r[0][j] + align[i][1] * r[1][j] + align[i][2] * r[2][j];
                    if j == 1 {
                        v
                    } else {
                        -v
                    }
                })
            });
            let q = match k {
                0 => {
                    pos[1] += self.lift;
                    head = delta;
                    // 头显保留矩阵，由公共的头部稳定逻辑计算最终四元数。
                    [0., 0., 0., 1.]
                }
                1 | 2 => {
                    pos[1] -= self.drop;
                    multiply(quat(delta), self.grip[k - 1])
                }
                _ => {
                    pos = add(pos, rotate(delta, self.offsets[k - 1]));
                    quat(delta)
                }
            };
            [pos[0], pos[1], pos[2], q[0], q[1], q[2], q[3]]
        });
        (devices, head)
    }
}

/// # Safety
/// 所有指针须对齐、有效且互不重叠。前四个输入和两个输出各有 n 帧，
/// 其余输入各为一个固定长度的标定数组。调用期间由 Python 持有全部数组。
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ardy_devices_v1(
    n: usize,
    rotations: *const Rotations,
    joints: *const [V; 27],
    transforms: *const [f64; 4],
    support: *const [V; 2],
    indices: *const [usize; 8],
    offsets: *const [V; 5],
    grip: *const [Q; 2],
    params: *const [f64; 4],
    out: *mut Devices,
    heads: *mut M,
) -> bool {
    catch_unwind(|| {
        if (*indices).iter().any(|&v| v >= 27) {
            return false;
        }
        let [scale, reach, drop, lift] = *params;
        let cal = Calibration {
            joints: &*indices,
            offsets: &*offsets,
            grip: &*grip,
            scale,
            reach,
            drop,
            lift,
        };
        for t in 0..n {
            let (devices, head) = cal.project(
                &*rotations.add(t),
                &*joints.add(t),
                *transforms.add(t),
                &*support.add(t),
            );
            if !devices
                .iter()
                .flatten()
                .chain(head.iter().flatten())
                .all(|v| v.is_finite())
            {
                return false;
            }
            out.add(t).write(devices);
            heads.add(t).write(head);
        }
        true
    })
    .unwrap_or(false)
}
