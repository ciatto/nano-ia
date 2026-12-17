use ciatto_nano_rust::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, fs, hint::black_box, path::Path, time::Instant};
const OLD: &str = "d861cdc4381b821e0cebcf1c27f92b77b1e47e86d0d9d7bdb1059862ef844819";
const NEW: &str = "657c588328ec70f0a644b99c8e0a9b252a229a9324a4d9b763eab751adaf6502";
const F: &str = "9f0aba264bf2d7a0ec33e2b2094be9c50d566e1bb2ba98264aba44dddc5ac284";
fn read(p: &Path) -> Vec<u8> {
    fs::read(p).unwrap()
}
fn verified(p: &Path, h: &str) -> Vec<u8> {
    let b = read(p);
    assert_eq!(sha(&b), h);
    b
}
fn adviser(root: &Path, new: bool) -> Adviser {
    let (p, h) = if new {
        ("round047/weighted.nano", NEW)
    } else {
        ("round046b/25000.nano", OLD)
    };
    let slot = Model::load(&read(&root.join(p)), h, SLOT).unwrap();
    let faq = Model::load(&read(&root.join("round044/faq-router-int4.nano")), F, FAQ).unwrap();
    let k: Value = serde_json::from_slice(&verified(
        &root.join("round044/faq-knowledge.json"),
        "eafffbff790a89acc67f603c40e15ccc1168247511f669a380659507375de2b4",
    ))
    .unwrap();
    assert_eq!(k["model_sha256"], F);
    let labels = k["labels"].as_array().unwrap();
    assert!(
        labels
            .iter()
            .map(|x| x.as_str().unwrap())
            .eq(FAQ.iter().copied())
    );
    let answers = labels
        .iter()
        .zip(k["answers"].as_array().unwrap())
        .filter_map(|(l, a)| {
            let s = a.as_str().unwrap();
            if s == "Não consigo responder a isso." {
                None
            } else {
                Some((l.as_str().unwrap().into(), s.into()))
            }
        })
        .collect();
    let cuts = if new {
        let p: Value = serde_json::from_slice(&verified(
            &root.join("round047/stage-policy.json"),
            "5b941258d7b3026f4a592e2e52a34d43e85e2434f84c49860a4ed6d352771609",
        ))
        .unwrap();
        assert_eq!(p["model_sha256"], NEW);
        serde_json::from_value(p["thresholds"].clone()).unwrap()
    } else {
        ["profile", "segment", "goal"]
            .into_iter()
            .map(|x| (x.into(), 0.871685266494751))
            .collect()
    };
    Adviser {
        slot,
        faq,
        answers,
        cuts,
        faq_cut: k["cutoff"].as_f64().unwrap(),
    }
}
#[derive(Clone, Deserialize)]
struct Row {
    stage: String,
    text: String,
    label: String,
    #[serde(default)]
    lang: String,
}
fn session<'a>(a: &'a Adviser, stage: &str) -> Session<'a> {
    let mut s = Session::new(a);
    match stage {
        "segment" => s.draft.profile = "business",
        "goal" => s.draft.profile = "personal",
        _ => {}
    }
    s
}
fn evaluate(a: &Adviser, rs: &[Row], use_session: bool) -> (Value, usize) {
    let (
        mut hits,
        mut known,
        mut correct,
        mut unknown,
        mut refused,
        mut false_s,
        mut wrong,
        mut checks,
    ) = (0, 0, 0, 0, 0, 0, 0, 0);
    for r in rs {
        let l = if use_session {
            let mut s = session(a, &r.stage);
            let before = s.draft.clone();
            let t = s.reply(&r.text);
            assert_eq!(s.draft, before);
            checks += 1;
            let l = if t.status == "suggest" {
                assert!(options(&r.stage).contains(&t.suggestion));
                checks += 1;
                t.suggestion
            } else {
                "unknown"
            };
            s.reply("sim");
            assert_eq!(s.draft == before, l == "unknown");
            checks += 1;
            l
        } else {
            let (l, c) = a.slot.predict(&format!("context{} {}", r.stage, r.text));
            if c >= a.cuts[&r.stage] && options(&r.stage).contains(&l) {
                l
            } else {
                "unknown"
            }
        };
        if l == r.label {
            hits += 1
        }
        if r.label == "unknown" {
            unknown += 1;
            if l == "unknown" {
                refused += 1
            } else {
                false_s += 1
            }
        } else {
            known += 1;
            if l == r.label {
                correct += 1
            } else if l != "unknown" {
                wrong += 1
            }
        }
    }
    (
        json!({"N":rs.len(),"Hits":hits,"KnownN":known,"KnownCorrect":correct,"UnknownN":unknown,"UnknownRefused":refused,"FalseSuggestions":false_s,"WrongKnown":wrong}),
        checks,
    )
}
fn timing(a: &Adviser, rs: &[Row]) -> Value {
    let mut v = vec![];
    for _ in 0..60 {
        for r in rs {
            let mut s = session(a, &r.stage);
            let t = Instant::now();
            black_box(s.reply(black_box(&r.text)));
            v.push(t.elapsed().as_nanos() as u64)
        }
    }
    v.sort_unstable();
    let q = |p: f64| v[(p * v.len() as f64).ceil() as usize - 1];
    json!({"n":v.len(),"p50_ns":q(0.5),"p95_ns":q(0.95),"p99_ns":q(0.99)})
}
fn candidate_eval(root: &Path, dir: &Path, receipt_sha: &str) {
    let sb = verified(
        &root.join("round048-opt/suites.json"),
        "7d38d05096f0c19f57c0e6263790d156400cdbe2021ca707bcd9473e0710f2c0",
    );
    let suites: HashMap<String, Vec<Row>> = serde_json::from_slice(&sb).unwrap();
    let receipt: Value =
        serde_json::from_slice(&verified(&dir.join("report.json"), receipt_sha)).unwrap();
    assert_eq!(receipt["promotion"], false);
    let base = adviser(root, true);
    let mut result = serde_json::Map::new();
    let mut checks = 0;
    for kind in ["baseline", "int4", "int8"] {
        let mut a = adviser(root, true);
        if kind != "baseline" {
            let meta = &receipt[kind];
            a.slot = Model::load(
                &read(&dir.join(format!("model-{kind}.nano"))),
                meta["sha256"].as_str().unwrap(),
                SLOT,
            )
            .unwrap();
            a.cuts = serde_json::from_value(meta["cutoffs"].clone()).unwrap();
            assert_eq!(a.cuts.len(), 3);
            for st in ["profile", "segment", "goal"] {
                assert!(a.cuts[st] > 0. && a.cuts[st] < 1.);
            }
        }
        let mut metrics = serde_json::Map::new();
        for (k, rs) in &suites {
            let (s, n) = evaluate(&a, rs, true);
            if !k.starts_with("fresh_") {
                checks += n;
            }
            if kind == "baseline" {
                assert_eq!(s, evaluate(&base, rs, true).0);
            }
            metrics.insert(k.clone(), s);
        }
        result.insert(
            kind.into(),
            json!({"metrics":metrics,"latency":timing(&a,&suites["fresh"])}),
        );
    }
    let report = json!({"version":"0.4.10-rust","experimental":true,"promotion":false,"receipt_sha256":receipt_sha,"suites_sha256":sha(&sb),"session_checks":checks,"external_actions":0,"results":result,"caveat":"Fixed historical regression suites; not a new independent test. No operational actions. Timings sequential on same device."});
    let out = serde_json::to_vec_pretty(&report).unwrap();
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("session-report.json"))
        .unwrap();
    f.write_all(&out).unwrap();
    f.sync_all().unwrap();
    println!("{}", String::from_utf8(out).unwrap());
}
fn extension_eval(root: &Path) {
    let dir = root.join("round0411-rust-extend");
    let receipt_sha = "00f64eea81e6955f9e7ba155c63c352c705f0a563e7b0cc826193c639f74d40c";
    let receipt: Value =
        serde_json::from_slice(&verified(&dir.join("report.json"), receipt_sha)).unwrap();
    let policy: Value = serde_json::from_slice(&verified(
        &dir.join("frozen-policy.json"),
        "37c3d6748783da755cdca55b69b1da1adc7f3222ac2e8d6672a2dcfe5021fcb3",
    ))
    .unwrap();
    assert_eq!(receipt["dataset_sha256"], policy["dataset_sha256"]);
    assert_eq!(receipt["supplement_sha256"], policy["supplement_sha256"]);
    assert_eq!(receipt["promotion"], false);
    for kind in ["int4", "int8"] {
        assert_eq!(receipt[kind]["sha256"], policy[kind]["sha256"]);
        assert_eq!(receipt[kind]["cutoffs"], policy[kind]["cutoffs"]);
    }
    let reference_dir = root.join("round0410-rust-refine");
    let reference: Value = serde_json::from_slice(&verified(
        &reference_dir.join("report.json"),
        "b44bf26ce24f50a8b969d37a27fb32dff274fd093aef209b743eefe761b34b63",
    ))
    .unwrap();
    assert_eq!(reference["int4"]["sha256"], receipt["reference_sha256"]);
    let sb = verified(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/0411-supplement.json"),
        "dd3822136ffb6c63ddc03830fffd6bf8166003b7ddb91b7db66ec95906056f5f",
    );
    let sup: Value = serde_json::from_slice(&sb).unwrap();
    let fresh: Vec<Row> = serde_json::from_value(sup["fresh"].clone()).unwrap();
    assert_eq!(fresh.len(), 84);
    let prior = verified(
        &root.join("round048-opt/suites.json"),
        "7d38d05096f0c19f57c0e6263790d156400cdbe2021ca707bcd9473e0710f2c0",
    );
    let suites: HashMap<String, Vec<Row>> = serde_json::from_slice(&prior).unwrap();
    let mut result = serde_json::Map::new();
    let mut checks = 0;
    for kind in ["baseline", "int4", "int8"] {
        let mut a = adviser(root, true);
        let (p, meta) = if kind == "baseline" {
            (reference_dir.join("model-int4.nano"), &reference["int4"])
        } else {
            (dir.join(format!("model-{kind}.nano")), &receipt[kind])
        };
        a.slot = Model::load(&read(&p), meta["sha256"].as_str().unwrap(), SLOT).unwrap();
        a.cuts = serde_json::from_value(meta["cutoffs"].clone()).unwrap();
        assert_eq!(a.cuts.len(), 3);
        for st in ["profile", "segment", "goal"] {
            assert!(a.cuts[st] > 0. && a.cuts[st] < 1.);
        }
        let (score, n) = evaluate(&a, &fresh, true);
        checks += n;
        let mut lang_scores = serde_json::Map::new();
        for lang in ["pt", "en", "es"] {
            let rows: Vec<_> = fresh.iter().filter(|r| r.lang == lang).cloned().collect();
            lang_scores.insert(lang.into(), evaluate(&a, &rows, true).0);
        }
        let mut reg = serde_json::Map::new();
        for (k, rs) in &suites {
            if !k.starts_with("fresh_") {
                let (s, n) = evaluate(&a, rs, true);
                checks += n;
                reg.insert(k.clone(), s);
            }
        }
        result.insert(kind.into(),json!({"fresh":score,"languages":lang_scores,"regression":reg,"latency":timing(&a,&fresh)}));
    }
    let report = json!({"version":"0.4.11-rust","experimental":true,"promotion":false,"receipt_sha256":receipt_sha,"supplement_sha256":sha(&sb),"session_checks":checks,"external_actions":0,"results":result,"caveat":"New synthetic same-author heldout rows, not independent external evaluation. Models and cutoffs fixed before evaluation. Session in memory only; sequential timing."});
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("session-report.json"))
        .unwrap();
    f.write_all(&serde_json::to_vec_pretty(&report).unwrap())
        .unwrap();
    f.sync_all().unwrap();
    println!("{}", serde_json::to_string(&report).unwrap());
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 3 && args[2] == "--extension" {
        extension_eval(Path::new(&args[1]));
        return;
    }
    if args.len() == 5 && args[2] == "--candidate" {
        candidate_eval(Path::new(&args[1]), Path::new(&args[3]), &args[4]);
        return;
    }
    assert_eq!(args.len(), 2);
    let root = Path::new(&args[1]);
    let sb = verified(
        &root.join("round048-opt/suites.json"),
        "7d38d05096f0c19f57c0e6263790d156400cdbe2021ca707bcd9473e0710f2c0",
    );
    let suites: HashMap<String, Vec<Row>> = serde_json::from_slice(&sb).unwrap();
    let prior: Value = serde_json::from_slice(&verified(
        &root.join("round048-opt/report.json"),
        "3009f81980464a3eb34e868f556d7d9916f7f5afb2a727d3a027d520bf4114cd",
    ))
    .unwrap();
    let (a, b) = (adviser(root, false), adviser(root, true));
    let mut metrics = serde_json::Map::new();
    let mut checks = 0;
    let mut compared = 0;
    for (k, rs) in &suites {
        let (x, _) = evaluate(&a, rs, false);
        let (y, _) = evaluate(&b, rs, false);
        let (u, na) = evaluate(&a, rs, true);
        let (v, nb) = evaluate(&b, rs, true);
        let m = json!({"046b_neural":x,"047_neural":y,"046b_session":u,"048_session":v});
        assert_eq!(m, prior["metrics"][k], "{k} parity");
        metrics.insert(k.clone(), m);
        compared += 4;
        if !k.starts_with("fresh_") {
            checks += na + nb
        }
    }
    assert_eq!(checks, 2073);
    let q: Value =
        serde_json::from_slice(&read(&root.join("round047/go-postcal-input.json"))).unwrap();
    let mut parity = 0;
    let mut delta = 0f64;
    for spec in q.as_array().unwrap() {
        let newer = spec["name"] == "weighted";
        let m = if newer { &b.slot } else { &a.slot };
        for row in spec["rows"].as_array().unwrap() {
            let (l, c) = m.predict(row["context"].as_str().unwrap());
            assert_eq!(l, row["raw"].as_str().unwrap());
            delta = delta.max((c - row["confidence"].as_f64().unwrap()).abs());
            parity += 1
        }
    }
    assert!(delta < 1e-5);
    let bytes = read(&root.join("round047/weighted.nano"));
    let mut tampered = bytes.clone();
    tampered[100] ^= 1;
    assert!(Model::load(&tampered, NEW, SLOT).is_err());
    assert!(Model::load(&bytes, NEW, FAQ).is_err());
    assert!(Model::load(&bytes[..100], &sha(&bytes[..100]), SLOT).is_err());
    for (seq, yes) in [
        (
            ["a segunda opção", "a primeira opção", "a terceira opção"],
            "sim",
        ),
        (
            ["the second option", "the first option", "the third option"],
            "yes",
        ),
        (
            [
                "la segunda opción",
                "la primera opción",
                "la tercera opción",
            ],
            "sí",
        ),
    ] {
        let mut s = Session::new(&b);
        for t in seq {
            let before = s.draft.clone();
            assert_eq!(s.reply(t).status, "suggest");
            assert_eq!(s.draft, before);
            assert_eq!(s.reply("sim?").status, "clarify");
            assert_eq!(s.draft, before);
            assert_eq!(s.reply(t).status, "suggest");
            s.reply(yes);
        }
        assert_eq!(
            s.draft,
            Draft {
                profile: "business",
                segment: "retail",
                goal: "sales"
            }
        );
        assert_eq!(s.reply("reset").status, "reset");
        assert_eq!(s.draft, Draft::default());
    }
    let latency = json!({"rust_old":timing(&a,&suites["fresh"]),"rust_new":timing(&b,&suites["fresh"]),"go_recorded":prior["latency"]});
    let report = json!({"version":"0.4.9-rust","experimental":true,"promotion":false,"suite_metric_groups_equal":compared,"neural_predictions_equal":parity,"max_confidence_delta_vs_pytorch":delta,"session_checks":checks,"external_actions":0,"weights_and_faq_bytes":27800,"metrics":metrics,"latency":latency,"caveat":"Rust run compares recorded Go results, not concurrent timing; existing synthetic suites, no new quality claim. No product integration or training."});
    let out = serde_json::to_vec_pretty(&report).unwrap();
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open("report.json")
        .unwrap();
    f.write_all(&out).unwrap();
    println!("{}", String::from_utf8(out).unwrap());
}
