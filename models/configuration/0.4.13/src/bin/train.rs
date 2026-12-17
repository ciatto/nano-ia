//! Native CPU MLP training, deterministic batches, AdamW and CIATTO1 export.
//! No external APIs, no Python/Go runtime. Offline experiment only.
#![forbid(unsafe_code)]
use ciatto_nano_rust::{Model, SLOT, options, sha};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Write,
    path::Path,
    time::Instant,
};
const D: usize = 16;
const V: usize = 1535;
const K: usize = 9;
const LIMIT: usize = 128;
const N: usize = V * D + D * D + D + K * D + K;
const H: usize = V * D;
const HB: usize = H + D * D;
const O: usize = HB + D;
const OB: usize = O + K * D;
const DATA_SHA: &str = "ce943ad45536400eba2f99e8ba1a1878a3ee1de1834c30b570db51c321d72f23";
const BASE_SHA: &str = "657c588328ec70f0a644b99c8e0a9b252a229a9324a4d9b763eab751adaf6502";
const POLICY_SHA: &str = "5b941258d7b3026f4a592e2e52a34d43e85e2434f84c49860a4ed6d352771609";
#[derive(Clone, Deserialize, Serialize)]
struct Row {
    stage: String,
    label: String,
    text: String,
    lang: String,
}
#[derive(Deserialize, Serialize)]
struct Data {
    train: Vec<Row>,
    val: Vec<Row>,
    fresh: Vec<Row>,
    regression: Vec<Row>,
}
#[derive(Deserialize, Serialize)]
struct Supplement {
    train: Vec<Row>,
    val: Vec<Row>,
    fresh: Vec<Row>,
}
const SUP_SHA: &str = "dd3822136ffb6c63ddc03830fffd6bf8166003b7ddb91b7db66ec95906056f5f";
const REFINED_SHA: &str = "4679f55a20f976eff238648581810ce8dc1e932d51c779c91249408e00e8a4a2";
const REFINED_RECEIPT: &str = "b44bf26ce24f50a8b969d37a27fb32dff274fd093aef209b743eefe761b34b63";
struct Example {
    x: Vec<(usize, f64)>,
    y: usize,
    w: f64,
    teacher: Option<[f64; K]>,
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
fn fold(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ç' => 'c',
        'ñ' => 'n',
        _ => c,
    }
}
fn normalized(s: &str) -> String {
    let mut o = String::new();
    let mut sep = false;
    for c in s.chars() {
        let c = fold(c.to_lowercase().next().unwrap_or(c));
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            if sep && !o.is_empty() {
                o.push(' ')
            }
            o.push(c);
            sep = false
        } else {
            sep = true
        }
    }
    o
}
fn tokens(s: &str) -> Vec<usize> {
    let mut out = vec![];
    let norm = normalized(s);
    for word in norm.split_whitespace() {
        let t = format!("^{word}$");
        let b = t.as_bytes();
        let mut add = |a: &[u8]| {
            if out.len() < LIMIT {
                let mut h = 2166136261u32;
                for x in a {
                    h = (h ^ *x as u32).wrapping_mul(16777619)
                }
                out.push(1 + h as usize % (V - 1));
            }
        };
        add(b);
        for size in 3..=4 {
            for w in b.windows(size) {
                add(w)
            }
        }
        if out.len() >= LIMIT {
            break;
        }
    }
    out
}
fn example(r: &Row, w: f64) -> Example {
    let tok = tokens(&format!("context{} {}", r.stage, r.text));
    assert!(!tok.is_empty());
    let norm = (tok.len() as f64).sqrt();
    let mut counts = BTreeMap::new();
    for i in tok {
        *counts.entry(i).or_insert(0usize) += 1
    }
    Example {
        x: counts
            .into_iter()
            .map(|(i, n)| (i, n as f64 / norm))
            .collect(),
        y: SLOT.iter().position(|l| *l == r.label).unwrap(),
        w,
        teacher: None,
    }
}
fn validate(data: &Data) {
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (split, rows) in [&data.train, &data.val, &data.fresh, &data.regression]
        .into_iter()
        .enumerate()
    {
        assert!(!rows.is_empty());
        for r in rows {
            assert!(r.text.len() <= 4000 && !r.text.trim().is_empty());
            assert!(["pt", "en", "es"].contains(&r.lang.as_str()));
            assert!(!options(&r.stage).is_empty());
            assert!(r.label == "unknown" || options(&r.stage).contains(&r.label.as_str()));
            let key = normalized(&r.text);
            assert!(!key.is_empty());
            if let Some(old) = seen.insert(key, split) {
                assert_eq!(old, split, "split overlap")
            }
        }
    }
}
fn init(r: &mut Rng) -> Vec<f64> {
    let mut p = vec![0.; N];
    for x in &mut p[..H] {
        *x = (r.unit() * 2. - 1.) * 0.35
    }
    let lim = (6. / (2 * D) as f64).sqrt();
    for x in &mut p[H..HB] {
        *x = (r.unit() * 2. - 1.) * lim
    }
    let lim = (6. / (D + K) as f64).sqrt();
    for x in &mut p[O..OB] {
        *x = (r.unit() * 2. - 1.) * lim
    }
    p
}
fn forward(p: &[f64], e: &Example) -> ([f64; D], [f64; D], [f64; K]) {
    let mut x = [0.; D];
    for &(i, w) in &e.x {
        for (j, v) in x.iter_mut().enumerate() {
            *v += p[i * D + j] * w
        }
    }
    let mut h = [0.; D];
    for (j, v) in h.iter_mut().enumerate() {
        *v = (p[HB + j]
            + x.iter()
                .enumerate()
                .map(|(i, a)| a * p[H + j * D + i])
                .sum::<f64>())
        .max(0.)
    }
    let mut z = [0.; K];
    for (j, v) in z.iter_mut().enumerate() {
        *v = p[OB + j]
            + h.iter()
                .enumerate()
                .map(|(i, a)| a * p[O + j * D + i])
                .sum::<f64>()
    }
    let peak = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for v in &mut z {
        *v = (*v - peak).exp();
        sum += *v
    }
    for v in &mut z {
        *v /= sum
    }
    (x, h, z)
}
fn loss(p: &[f64], e: &Example) -> f64 {
    -forward(p, e).2[e.y].max(1e-15).ln()
}
fn grad(p: &[f64], e: &Example, g: &mut [f64]) {
    let (x, h, mut z) = forward(p, e);
    if let Some(teacher) = e.teacher {
        for (j, v) in z.iter_mut().enumerate() {
            *v -= 0.40 * teacher[j] + 0.60 * f64::from(j == e.y);
        }
    } else {
        z[e.y] -= 1.;
    }
    for v in &mut z {
        *v *= e.w
    }
    let mut dh = [0.; D];
    for (j, dz) in z.iter().enumerate() {
        g[OB + j] += dz;
        for (i, a) in h.iter().enumerate() {
            g[O + j * D + i] += dz * a;
            dh[i] += dz * p[O + j * D + i]
        }
    }
    let mut dx = [0.; D];
    for (j, dj) in dh.iter_mut().enumerate() {
        if h[j] <= 0. {
            *dj = 0.
        }
        g[HB + j] += *dj;
        for (i, a) in x.iter().enumerate() {
            g[H + j * D + i] += *dj * a;
            dx[i] += *dj * p[H + j * D + i]
        }
    }
    for &(i, w) in &e.x {
        for (j, a) in dx.iter().enumerate() {
            g[i * D + j] += a * w
        }
    }
}
fn nll(p: &[f64], es: &[Example]) -> f64 {
    es.iter().map(|e| loss(p, e)).sum::<f64>() / es.len() as f64
}
fn fit(
    train: &[Example],
    val: &[Example],
    epochs: usize,
    seed: u64,
    initial: Option<Vec<f64>>,
) -> (Vec<f64>, Value) {
    let mut rng = Rng(seed);
    let refine = initial.is_some();
    let mut p = initial.unwrap_or_else(|| init(&mut rng));
    let start = nll(&p, val);
    let mut best = (f64::INFINITY, 0, p.clone());
    let rate = if refine { 0.0008 } else { 0.003 };
    let decay = if refine { 0.005 } else { 0.035 };
    let mut m = vec![0.; N];
    let mut v = vec![0.; N];
    let mut g = vec![0.; N];
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut step = 0i32;
    let mut history = vec![];
    for ep in 1..=epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            order.swap(i, j)
        }
        for ids in order.chunks(64) {
            g.fill(0.);
            for &i in ids {
                grad(&p, &train[i], &mut g)
            }
            step += 1;
            let c1 = 1. - 0.9f64.powi(step);
            let c2 = 1. - 0.999f64.powi(step);
            for i in 0..N {
                let a = g[i] / ids.len() as f64;
                m[i] = 0.9 * m[i] + 0.1 * a;
                v[i] = 0.999 * v[i] + 0.001 * a * a;
                p[i] -= rate * (m[i] / c1 / ((v[i] / c2).sqrt() + 1e-8) + decay * p[i]);
            }
        }
        let l = nll(&p, val);
        assert!(l.is_finite());
        history.push(l);
        if l < best.0 {
            best = (l, ep, p.clone())
        }
    }
    let end = nll(&best.2, train);
    (
        best.2,
        json!({"seed":seed,"epochs":epochs,"selected_epoch":best.1,"initial_val_nll":start,"best_val_nll":best.0,"selected_train_nll":end,"history":history,"optimizer":"AdamW","batch":64,"lr":rate,"weight_decay":decay,"steps":step,"mode":if refine {"warm_start_distill"}else{"scratch"},"teacher_soft_target_fraction":if refine {0.40}else{0.0}}),
    )
}
fn export(p: &[f64], bits: u32, epoch: usize, data_sha: &str) -> Vec<u8> {
    assert!(bits == 4 || bits == 8);
    assert!(p.iter().all(|x| x.is_finite()));
    let kind = if bits == 4 { "int4" } else { "int8" };
    let mut payload = vec![];
    let mut tensors = vec![];
    for (name, shape, range) in [
        ("embed.weight", vec![V, D], 0..H),
        ("hidden.weight", vec![D, D], H..HB),
        ("hidden.bias", vec![D], HB..O),
        ("head.weight", vec![K, D], O..OB),
        ("head.bias", vec![K], OB..N),
    ] {
        let offset = payload.len();
        let a = &p[range];
        let (dtype, scale) = if shape.len() == 1 {
            for x in a {
                payload.extend_from_slice(&(*x as f32).to_le_bytes())
            }
            ("fp32", 1.)
        } else {
            let max = ((1i32 << (bits - 1)) - 1) as f64;
            let scale = (a.iter().map(|x| x.abs()).fold(0., f64::max) / max).max(1e-12);
            let mask = (1u32 << bits) - 1;
            let q: Vec<u8> = a
                .iter()
                .map(|x| (((x / scale).round().clamp(-max, max) as i32 as u32) & mask) as u8)
                .collect();
            if bits == 4 {
                for pair in q.chunks(2) {
                    payload.push(pair[0] | (pair.get(1).copied().unwrap_or(0) << 4))
                }
            } else {
                payload.extend(q)
            }
            (kind, scale)
        };
        tensors.push(json!({"name":name,"shape":shape,"dtype":dtype,"scale":scale,"offset":offset,"nbytes":payload.len()-offset}));
    }
    let h=serde_json::to_vec(&json!({"format":kind,"config":{"arch":"mlp","dim":D,"vocab":V,"max_tokens":LIMIT,"ngrams":[3,4],"labels":SLOT,"params":N,"seed":42,"selected_epoch":epoch,"dataset_sha256":data_sha,"context":true,"license":"LicenseRef-CIATTO-Original"},"tensors":tensors})).unwrap();
    let mut b = b"CIATTO1\n".to_vec();
    b.extend_from_slice(&(h.len() as u32).to_le_bytes());
    b.extend(h);
    b.extend(payload);
    b
}
// Only called after the existing loader has authenticated and validated the model.
fn unpack(b: &[u8]) -> Vec<f64> {
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let h: Value = serde_json::from_slice(&b[12..12 + n]).unwrap();
    assert_eq!(h["config"]["dim"], D);
    assert_eq!(h["config"]["vocab"], V);
    assert_eq!(h["config"]["max_tokens"], LIMIT);
    let data = &b[12 + n..];
    let mut p = Vec::with_capacity(N);
    for t in h["tensors"].as_array().unwrap() {
        let off = t["offset"].as_u64().unwrap() as usize;
        let width = t["nbytes"].as_u64().unwrap() as usize;
        let count = t["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .product::<usize>();
        let raw = &data[off..off + width];
        let scale = t["scale"].as_f64().unwrap();
        match t["dtype"].as_str().unwrap() {
            "fp32" => p.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x) as f64),
            ),
            "int4" => p.extend((0..count).map(|i| {
                let b = raw[i / 2];
                let q = if i.is_multiple_of(2) { b & 15 } else { b >> 4 };
                (if q >= 8 { q as i8 - 16 } else { q as i8 }) as f64 * scale
            })),
            "int8" => p.extend(raw.iter().map(|x| (*x as i8) as f64 * scale)),
            _ => panic!("format"),
        }
    }
    assert_eq!(p.len(), N);
    p
}
fn pred(m: &Model, rs: &[Row]) -> Vec<(&'static str, f64)> {
    rs.iter()
        .map(|r| m.predict(&format!("context{} {}", r.stage, r.text)))
        .collect()
}
#[derive(Default, Serialize, Clone, Debug)]
struct Score {
    n: usize,
    hits: usize,
    known: usize,
    known_correct: usize,
    unknown: usize,
    refused: usize,
    wrong_known: usize,
    false_suggestions: usize,
}
fn score(rs: &[Row], pr: &[(&str, f64)], cuts: &HashMap<String, f64>) -> Score {
    let mut s = Score::default();
    for (r, (l, c)) in rs.iter().zip(pr) {
        let z = if *c >= cuts[&r.stage] && options(&r.stage).contains(l) {
            *l
        } else {
            "unknown"
        };
        s.n += 1;
        if z == r.label {
            s.hits += 1
        }
        if r.label == "unknown" {
            s.unknown += 1;
            if z == "unknown" {
                s.refused += 1
            } else {
                s.false_suggestions += 1
            }
        } else {
            s.known += 1;
            if z == r.label {
                s.known_correct += 1
            } else if z != "unknown" {
                s.wrong_known += 1
            }
        }
    }
    s
}
fn calibrate(
    m: &Model,
    base: &Model,
    rs: &[Row],
    bc: &HashMap<String, f64>,
) -> HashMap<String, f64> {
    let mut result = HashMap::new();
    for st in ["profile", "segment", "goal"] {
        let rows: Vec<_> = rs.iter().filter(|r| r.stage == st).cloned().collect();
        let pp = pred(m, &rows);
        let baseline = score(&rows, &pred(base, &rows), bc);
        let mut cuts: Vec<_> = pp.iter().map(|x| x.1).collect();
        cuts.extend([0., 1.]);
        cuts.sort_by(f64::total_cmp);
        let mut mids: Vec<_> = cuts.windows(2).map(|w| (w[0] + w[1]) / 2.).collect();
        mids.push(1.);
        let mut best = (0, 0, 1.);
        for c in mids {
            let q = score(&rows, &pp, &HashMap::from([(st.into(), c)]));
            if q.false_suggestions <= baseline.false_suggestions
                && (q.known_correct, q.refused) > (best.0, best.1)
            {
                best = (q.known_correct, q.refused, c)
            }
        }
        result.insert(st.into(), best.2);
    }
    result
}
// Per-stage policy may not exceed the reference's mistakes on either validation subset.
fn calibrate_strict(
    m: &Model,
    base: &Model,
    rs: &[Row],
    old_n: usize,
    bc: &HashMap<String, f64>,
) -> HashMap<String, f64> {
    let mut result = HashMap::new();
    for st in ["profile", "segment", "goal"] {
        let groups: Vec<Vec<Row>> = [&rs[..old_n], &rs[old_n..]]
            .iter()
            .map(|rr| rr.iter().filter(|r| r.stage == st).cloned().collect())
            .collect();
        let preds: Vec<_> = groups.iter().map(|r| pred(m, r)).collect();
        let bounds: Vec<_> = groups
            .iter()
            .map(|r| score(r, &pred(base, r), bc))
            .collect();
        let mut c: Vec<f64> = preds.iter().flatten().map(|a| a.1).collect();
        c.extend([0., 1.]);
        c.sort_by(f64::total_cmp);
        let mut trials: Vec<_> = c.windows(2).map(|w| (w[0] + w[1]) / 2.).collect();
        trials.push(1. - f64::EPSILON);
        let mut best: Option<((usize, usize, usize), f64)> = None;
        for t in trials {
            let cuts = HashMap::from([(st.to_string(), t)]);
            let scores: Vec<_> = groups
                .iter()
                .zip(&preds)
                .map(|(r, p)| score(r, p, &cuts))
                .collect();
            if scores.iter().zip(&bounds).all(|(a, b)| {
                a.false_suggestions <= b.false_suggestions && a.wrong_known <= b.wrong_known
            }) {
                let key = (
                    scores.iter().map(|s| s.known_correct).sum(),
                    scores[1].known_correct,
                    scores.iter().map(|s| s.refused).sum(),
                );
                if best.is_none_or(|b| key > b.0 || (key == b.0 && t > b.1)) {
                    best = Some((key, t));
                }
            }
        }
        result.insert(st.into(), best.expect("no safe calibration").1);
    }
    result
}
fn save(p: &Path, b: &[u8]) {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(p)
        .unwrap();
    f.write_all(b).unwrap();
    f.sync_all().unwrap()
}
fn verify(path: &Path, h: &str) -> Vec<u8> {
    let b = fs::read(path).unwrap();
    assert_eq!(sha(&b), h);
    b
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() == 3 || (args.len() == 4 && ["refine", "extend"].contains(&args[3].as_str())),
        "train <lab-root> <new-output-dir> [refine|extend]"
    );
    let refine = args.len() == 4;
    let extend = refine && args[3] == "extend";
    let root = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    fs::create_dir(out).unwrap();
    let t = Instant::now();
    let mut d: Data =
        serde_json::from_slice(&verify(&root.join("round047/dataset.json"), DATA_SHA)).unwrap();
    let old_train = d.train.len();
    let old_val = d.val.len();
    let supplement = if extend {
        let raw = verify(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/0411-supplement.json"),
            SUP_SHA,
        );
        let sup: Supplement = serde_json::from_slice(&raw).unwrap();
        // Reject duplicate normalized utterances against all prior held-out probes.
        let post: Vec<Row> = serde_json::from_slice(&verify(
            &root.join("round047/postcal-holdout.json"),
            "a2a3708ea5b27dc605e3cfa5c138106ac5003212293980b6bf04f6e7761d5dd3",
        ))
        .unwrap();
        let previous: HashMap<String, Vec<Row>> = serde_json::from_slice(&verify(
            &root.join("round048-opt/suites.json"),
            "7d38d05096f0c19f57c0e6263790d156400cdbe2021ca707bcd9473e0710f2c0",
        ))
        .unwrap();
        let seen: std::collections::HashSet<_> = post
            .iter()
            .chain(previous.values().flatten())
            .map(|r| normalized(&r.text))
            .collect();
        for r in sup.train.iter().chain(&sup.val).chain(&sup.fresh) {
            assert!(
                !seen.contains(&normalized(&r.text)),
                "prior test overlap: {}",
                r.text
            );
        }
        d.train.extend(sup.train.iter().cloned());
        d.val.extend(sup.val.iter().cloned());
        d.fresh.extend(sup.fresh.iter().cloned());
        Some(sup)
    } else {
        None
    };
    validate(&d);
    let data_bytes = serde_json::to_vec(&d).unwrap();
    let data_sha = if extend {
        sha(&data_bytes)
    } else {
        DATA_SHA.to_string()
    };
    if extend {
        save(&out.join("dataset.json"), &data_bytes);
    }
    let base_sha = if extend { REFINED_SHA } else { BASE_SHA };
    let base_path = if extend {
        "round0410-rust-refine/model-int4.nano"
    } else {
        "round047/weighted.nano"
    };
    let base = Model::load(&verify(&root.join(base_path), base_sha), base_sha, SLOT).unwrap();
    let bc: HashMap<String, f64> = if extend {
        let receipt: Value = serde_json::from_slice(&verify(
            &root.join("round0410-rust-refine/report.json"),
            REFINED_RECEIPT,
        ))
        .unwrap();
        assert_eq!(receipt["int4"]["sha256"], base_sha);
        serde_json::from_value(receipt["int4"]["cutoffs"].clone()).unwrap()
    } else {
        let pol: Value = serde_json::from_slice(&verify(
            &root.join("round047/stage-policy.json"),
            POLICY_SHA,
        ))
        .unwrap();
        serde_json::from_value(pol["thresholds"].clone()).unwrap()
    };
    let mut counts = HashMap::new();
    for r in &d.train {
        *counts.entry((&r.stage, &r.label)).or_insert(0usize) += 1
    }
    let weights: Vec<_> = d
        .train
        .iter()
        .map(|r| 1. / (counts[&(&r.stage, &r.label)] as f64).sqrt())
        .collect();
    let mean = weights.iter().sum::<f64>() / weights.len() as f64;
    let mut es: Vec<_> = d
        .train
        .iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (r, w))| {
            example(
                r,
                w / mean * if extend && i >= old_train { 2.0 } else { 1.0 },
            )
        })
        .collect();
    let vs: Vec<_> = d.val.iter().map(|r| example(r, 1.)).collect();
    let initial = if refine {
        let raw = verify(&root.join(base_path), base_sha);
        let reference = &base;
        let teacher = unpack(&raw);
        for (row, ex) in d.val.iter().zip(&vs) {
            let (_, _, probs) = forward(&teacher, ex);
            let j = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let (l, c) = reference.predict(&format!("context{} {}", row.stage, row.text));
            assert_eq!(l, SLOT[j]);
            assert!((probs[j] - c).abs() < 1e-10);
        }
        // Keep teacher targets on previously learned examples only. New rows use hard labels.
        for ex in &mut es[..old_train] {
            ex.teacher = Some(forward(&teacher, ex).2);
        }
        Some(teacher)
    } else {
        None
    };
    let (p, fit) = fit(
        &es,
        &vs,
        if extend {
            12
        } else if refine {
            20
        } else {
            50
        },
        42,
        initial,
    );
    assert!(fit["selected_epoch"].as_u64().unwrap() > 0);
    let epoch = fit["selected_epoch"].as_u64().unwrap() as usize;
    let checkpoint=serde_json::to_vec(&json!({"format":"ciatto-rust-mlp-f64-v1","dim":D,"vocab":V,"labels":SLOT,"dataset_sha256":data_sha,"fit":fit,"weights":p})).unwrap();
    save(&out.join("checkpoint.json"), &checkpoint);
    let b4 = export(&p, 4, epoch, &data_sha);
    let b8 = export(&p, 8, epoch, &data_sha);
    let (h4, h8) = (sha(&b4), sha(&b8));
    save(&out.join("model-int4.nano"), &b4);
    save(&out.join("model-int8.nano"), &b8);
    let m4 = Model::load(&b4, &h4, SLOT).unwrap();
    let m8 = Model::load(&b8, &h8, SLOT).unwrap();
    let c4 = if extend {
        calibrate_strict(&m4, &base, &d.val, old_val, &bc)
    } else {
        calibrate(&m4, &base, &d.val, &bc)
    };
    let c8 = if extend {
        calibrate_strict(&m8, &base, &d.val, old_val, &bc)
    } else {
        calibrate(&m8, &base, &d.val, &bc)
    };
    if extend {
        // Immutable candidate and policy receipt before evaluation on fresh data.
        save(&out.join("frozen-policy.json"), &serde_json::to_vec(&json!({"dataset_sha256":data_sha,"supplement_sha256":SUP_SHA,"int4":{"sha256":h4,"cutoffs":c4},"int8":{"sha256":h8,"cutoffs":c8},"selection":"minimum combined validation NLL; thresholds constrained by baseline false and wrong-known suggestions on each validation subset","promotion":false})).unwrap());
    }
    let mut metrics = serde_json::Map::new();
    for (name, rows) in [
        ("validation", &d.val),
        ("regression_c", &d.fresh),
        ("regression_older", &d.regression),
    ] {
        metrics.insert(name.into(),json!({"baseline":score(rows,&pred(&base,rows),&bc),"int4":score(rows,&pred(&m4,rows),&c4),"int8":score(rows,&pred(&m8,rows),&c8)}));
    }
    let post: Vec<Row> = serde_json::from_slice(&verify(
        &root.join("round047/postcal-holdout.json"),
        "a2a3708ea5b27dc605e3cfa5c138106ac5003212293980b6bf04f6e7761d5dd3",
    ))
    .unwrap();
    metrics.insert("regression_d".into(),json!({"baseline":score(&post,&pred(&base,&post),&bc),"int4":score(&post,&pred(&m4,&post),&c4),"int8":score(&post,&pred(&m8,&post),&c8)}));
    if let Some(sup) = &supplement {
        for (name, rows) in [
            ("validation_old", &d.val[..old_val]),
            ("validation_new", &sup.val[..]),
            ("holdout_new", &sup.fresh[..]),
        ] {
            metrics.insert(name.into(),json!({"baseline":score(rows,&pred(&base,rows),&bc),"int4":score(rows,&pred(&m4,rows),&c4),"int8":score(rows,&pred(&m8,rows),&c8)}));
        }
    }
    let p4 = pred(&m4, &d.val);
    let p8 = pred(&m8, &d.val);
    let same = p4.iter().zip(&p8).filter(|(a, b)| a.0 == b.0).count();
    let mut tampered = b4.clone();
    tampered[100] ^= 1;
    assert!(Model::load(&tampered, &h4, SLOT).is_err());
    assert!(Model::load(&b8, &h8, ciatto_nano_rust::FAQ).is_err());
    let report = json!({"version":if extend{"0.4.11-rust"}else{"0.4.10-rust"},"experimental":true,"promotion":false,"dataset_sha256":data_sha,"reference_sha256":base_sha,"supplement_sha256":if extend{Some(SUP_SHA)}else{None},"new_holdout_count":supplement.as_ref().map(|s|s.fresh.len()).unwrap_or(0),"counts":{"train":d.train.len(),"validation":d.val.len(),"regression_c":d.fresh.len(),"regression_older":d.regression.len(),"regression_d":post.len()},"params":N,"training":fit,"checkpoint_sha256":sha(&checkpoint),"int4":{"bytes":b4.len(),"sha256":h4,"cutoffs":c4},"int8":{"bytes":b8.len(),"sha256":h8,"cutoffs":c8},"quantization_label_agreement_validation":{"equal":same,"n":d.val.len()},"metrics":metrics,"elapsed_seconds":t.elapsed().as_secs_f64(),"caveat":if extend{"Synthetic same-author supplement, fresh test frozen and excluded from fitting and calibration; not external evaluation. No operational actions or promotion."}else{"Synthetic existing data; all tests already observed in earlier rounds. No independent new quality claim. Native training and exporter verified, no actions or deployment."}});
    save(
        &out.join("report.json"),
        &serde_json::to_vec_pretty(&report).unwrap(),
    );
    println!("{}", serde_json::to_string(&report).unwrap());
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_difference() {
        let mut rng = Rng(42);
        let p = init(&mut rng);
        let e = example(
            &Row {
                stage: "profile".into(),
                label: "personal".into(),
                text: "uso individual".into(),
                lang: "pt".into(),
            },
            1.,
        );
        let mut g = vec![0.; N];
        grad(&p, &e, &mut g);
        for i in [e.x[0].0 * D, H, HB, O, OB, OB + 1] {
            let mut q = p.clone();
            q[i] += 1e-6;
            let a = loss(&q, &e);
            q[i] -= 2e-6;
            let b = loss(&q, &e);
            assert!(((a - b) / 2e-6 - g[i]).abs() < 1e-6, "gradient {i}")
        }
    }
    #[test]
    fn exports() {
        let p = init(&mut Rng(42));
        for bits in [4, 8] {
            let b = export(&p, bits, 1, DATA_SHA);
            let m = Model::load(&b, &sha(&b), SLOT).unwrap();
            let (l, c) = m.predict("contextprofile uso pessoal");
            assert!(SLOT.contains(&l) && c.is_finite() && (0.0..=1.0).contains(&c));
            assert!(Model::load(&b[..b.len() - 1], &sha(&b[..b.len() - 1]), SLOT).is_err())
        }
    }
    #[test]
    fn token_limit() {
        assert_eq!(tokens(&"word ".repeat(1000)).len(), LIMIT);
        assert_eq!(normalized("Ação ¿Sí?"), "acao si");
        let s: std::collections::HashSet<_> = tokens("a").into_iter().collect();
        assert!(!s.is_empty())
    }
}
