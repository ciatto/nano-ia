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
fn session<'a>(a: &'a Adviser, stage: &str, strict: bool) -> Session<'a> {
    let mut s = if strict {
        Session::new_strict(a)
    } else {
        Session::new(a)
    };
    match stage {
        "segment" => s.draft.profile = "business",
        "goal" => s.draft.profile = "personal",
        _ => {}
    }
    s
}
fn evaluate(a: &Adviser, rs: &[Row], strict: bool) -> (Value, usize) {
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
        let l = {
            let mut s = session(a, &r.stage, strict);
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
fn timing(a: &Adviser, rs: &[Row], strict: bool) -> Value {
    let mut v = vec![];
    for _ in 0..60 {
        for r in rs {
            let mut s = session(a, &r.stage, strict);
            let t = Instant::now();
            black_box(s.reply(black_box(&r.text)));
            v.push(t.elapsed().as_nanos() as u64)
        }
    }
    v.sort_unstable();
    let q = |p: f64| v[(p * v.len() as f64).ceil() as usize - 1];
    json!({"n":v.len(),"p50_ns":q(0.5),"p95_ns":q(0.95),"p99_ns":q(0.99)})
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 2);
    let root = Path::new(&args[1]);
    let dir = root.join("round0412-rust");
    let mut a = adviser(root, true);
    let refdir = root.join("round0410-rust-refine");
    let rec: Value = serde_json::from_slice(&verified(
        &refdir.join("report.json"),
        "b44bf26ce24f50a8b969d37a27fb32dff274fd093aef209b743eefe761b34b63",
    ))
    .unwrap();
    let meta = &rec["int4"];
    assert_eq!(
        meta["sha256"],
        "4679f55a20f976eff238648581810ce8dc1e932d51c779c91249408e00e8a4a2"
    );
    a.slot = Model::load(
        &read(&refdir.join("model-int4.nano")),
        meta["sha256"].as_str().unwrap(),
        SLOT,
    )
    .unwrap();
    a.cuts = serde_json::from_value(meta["cutoffs"].clone()).unwrap();
    let mut suites: HashMap<String, Vec<Row>> = serde_json::from_slice(&verified(
        &root.join("round048-opt/suites.json"),
        "7d38d05096f0c19f57c0e6263790d156400cdbe2021ca707bcd9473e0710f2c0",
    ))
    .unwrap();
    suites.retain(|k, _| !k.starts_with("fresh_"));
    let supplement: Value = serde_json::from_slice(&verified(
        &root.join("round049-rust/fixtures/0411-supplement.json"),
        "dd3822136ffb6c63ddc03830fffd6bf8166003b7ddb91b7db66ec95906056f5f",
    ))
    .unwrap();
    suites.insert(
        "0411".into(),
        serde_json::from_value(supplement["fresh"].clone()).unwrap(),
    );
    let holdout = read(&dir.join("holdout.json"));
    let fresh: Vec<Row> = serde_json::from_slice(&holdout).unwrap();
    assert_eq!(fresh.len(), 60);
    let old: Value = serde_json::from_slice(&verified(
        &root.join("round047/dataset.json"),
        "ce943ad45536400eba2f99e8ba1a1878a3ee1de1834c30b570db51c321d72f23",
    ))
    .unwrap();
    let norm = |t: &str| {
        t.to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut seen = std::collections::HashSet::new();
    for v in old
        .as_object()
        .unwrap()
        .values()
        .chain(supplement.as_object().unwrap().values())
    {
        if let Some(rr) = v.as_array() {
            for r in rr {
                if let Some(t) = r["text"].as_str() {
                    seen.insert(norm(t));
                }
            }
        }
    }
    for rr in suites.values() {
        for r in rr {
            seen.insert(norm(&r.text));
        }
    }
    assert!(fresh.iter().all(|r| !seen.contains(&norm(&r.text))));
    let mut metrics = serde_json::Map::new();
    let mut checks = 0;
    for (k, rs) in suites
        .iter()
        .chain(std::iter::once((&"0412".to_string(), &fresh)))
    {
        let (old, n) = evaluate(&a, rs, false);
        let (strict, m) = evaluate(&a, rs, true);
        checks += n + m;
        metrics.insert(k.clone(), json!({"baseline":old,"strict":strict}));
    }
    let mut languages = serde_json::Map::new();
    for lang in ["pt", "en", "es"] {
        let rs: Vec<_> = fresh.iter().filter(|r| r.lang == lang).cloned().collect();
        languages.insert(
            lang.into(),
            json!({"baseline":evaluate(&a,&rs,false).0,"strict":evaluate(&a,&rs,true).0}),
        );
    }
    let mut checks_controls = 0;
    for (seq, yes) in [
        (["business", "retail", "sales"], "yes"),
        (["empresa", "loja", "vendas"], "sim"),
        (["empresa", "tienda", "ventas"], "sí"),
    ] {
        let mut s = Session::new_strict(&a);
        for text in seq {
            let before = s.draft.clone();
            assert_eq!(s.reply(text).status, "suggest");
            assert_eq!(s.draft, before);
            assert_eq!(s.reply("sim?").status, "clarify");
            assert_eq!(s.draft, before);
            assert_eq!(s.reply(text).status, "suggest");
            s.reply(yes);
            checks_controls += 5;
        }
        assert_eq!(
            s.draft,
            Draft {
                profile: "business",
                segment: "retail",
                goal: "sales"
            }
        );
        checks_controls += 1;
    }
    let report = json!({"version":"0.4.12-rust","experimental":true,"promotion":false,"weights_sha256":meta["sha256"],"holdout_sha256":sha(&holdout),"metrics":metrics,"languages":languages,"session_checks":checks,"control_checks":checks_controls,"external_actions":0,"latency":{"baseline":timing(&a,&fresh,false),"strict":timing(&a,&fresh,true)},"caveat":"Frozen 0.4.10 weights; guard opt-in; fresh same-author synthetic probes, not external evaluation. No retraining or external actions."});
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("report.json"))
        .unwrap();
    f.write_all(&serde_json::to_vec_pretty(&report).unwrap())
        .unwrap();
    f.sync_all().unwrap();
    println!("{}", serde_json::to_string(&report).unwrap());
}
