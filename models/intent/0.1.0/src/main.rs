use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs, io,
    process::ExitCode,
};

const LABELS: [&str; 3] = ["queue_status", "open_manual", "contact_support"];
const UNKNOWN: &str = "unknown";
const MODEL: &str = include_str!("../model/ciatto-nano-intent-0.1.0.tsv");
const TRAIN: &str = include_str!("../data/train.tsv");
const EVAL: &str = include_str!("../data/eval.tsv");
const HEADER: &str = "nano-ia/1\tqueue_status\topen_manual\tcontact_support";
const MIN_EVIDENCE: usize = 2;
const MIN_MARGIN: f64 = 1.25;

type Counts = [u64; 3];
type Weights = BTreeMap<String, Counts>;
type Record<'a> = (&'a str, &'a str, &'a str);

fn rows(data: &str) -> impl Iterator<Item = Record<'_>> {
    data.lines().filter(|line| !line.is_empty()).map(|line| {
        let mut cols = line.splitn(3, '\t');
        (
            cols.next().unwrap(),
            cols.next().unwrap(),
            cols.next().unwrap(),
        )
    })
}

fn tokens(text: &str) -> BTreeSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn train() -> Weights {
    let mut weights: Weights = BTreeMap::new();
    for (_, label, text) in rows(TRAIN) {
        let class = LABELS.iter().position(|&known| known == label).unwrap();
        for word in tokens(text) {
            weights.entry(word).or_default()[class] += 1;
        }
    }
    weights
}

fn encode(weights: &Weights) -> String {
    use std::fmt::Write;
    let mut tsv = format!("{HEADER}\n");
    for (word, [a, b, c]) in weights {
        writeln!(&mut tsv, "{word}\t{a}\t{b}\t{c}").unwrap();
    }
    tsv
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Nano model")
}

fn decode(tsv: &str) -> Result<Weights, Box<dyn Error>> {
    let mut lines = tsv.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid().into());
    }
    let mut out = BTreeMap::new();
    for line in lines {
        let mut col = line.split('\t');
        let word = col.next().filter(|s| !s.is_empty()).ok_or_else(invalid)?;
        let a = col.next().ok_or_else(invalid)?.parse::<u64>()?;
        let b = col.next().ok_or_else(invalid)?.parse::<u64>()?;
        let c = col.next().ok_or_else(invalid)?.parse::<u64>()?;
        if a.max(b).max(c) > 1_000_000u64
            || [a, b, c] == [0, 0, 0]
            || col.next().is_some()
            || out.insert(word.to_owned(), [a, b, c]).is_some()
            || out.len() > 65_536
        {
            return Err(invalid().into());
        }
    }
    if out.is_empty() {
        return Err(invalid().into());
    }
    Ok(out)
}

fn classify(weights: &Weights, text: &str) -> &'static str {
    if text.len() > 4096 {
        return UNKNOWN;
    }
    let known: Vec<_> = tokens(text)
        .iter()
        .filter_map(|word| weights.get(word))
        .collect();
    if known.len() < MIN_EVIDENCE {
        return UNKNOWN;
    }
    let mut total = [0u64; 3];
    let mut score = [0f64; 3];
    let mut anchors = [false; 3];
    for counts in weights.values() {
        for i in 0..3 {
            total[i] += counts[i];
        }
    }
    for counts in &known {
        for i in 0..3 {
            if counts[i] >= 2 && counts.iter().filter(|n| **n > 0).count() == 1 {
                anchors[i] = true;
            }
            score[i] += ((counts[i] + 1) as f64 / (total[i] + weights.len() as u64) as f64).ln();
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    if anchors.iter().filter(|yes| **yes).count() > 1
        || score[order[0]] - score[order[1]] < MIN_MARGIN
    {
        UNKNOWN
    } else {
        LABELS[order[0]]
    }
}

#[derive(Default)]
struct Stats {
    n: usize,
    correct: usize,
    accepted: usize,
    accepted_correct: usize,
    unknown: usize,
    rejected_unknown: usize,
}

fn metrics(weights: &Weights) {
    let mut stats: BTreeMap<&str, Stats> = BTreeMap::new();
    for (lang, expected, text) in rows(EVAL) {
        let actual = classify(weights, text);
        for key in ["all", lang] {
            let s = stats.entry(key).or_default();
            s.n += 1;
            s.correct += usize::from(expected == actual);
            s.accepted += usize::from(actual != UNKNOWN);
            s.accepted_correct += usize::from(expected == actual && actual != UNKNOWN);
            s.unknown += usize::from(expected == UNKNOWN);
            s.rejected_unknown += usize::from(expected == UNKNOWN && actual == UNKNOWN);
        }
        if expected != actual {
            println!("mismatch\t{lang}\t{expected}\t{actual}\t{text}");
        }
    }
    for (lang, s) in stats {
        println!(
            "{lang}: correct={}/{} accepted={}/{} accepted_correct={}/{} rejected_unknown={}/{}",
            s.correct,
            s.n,
            s.accepted,
            s.n,
            s.accepted_correct,
            s.accepted,
            s.rejected_unknown,
            s.unknown
        );
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, path] if cmd == "train" => fs::write(path, encode(&train()))?,
        [cmd] if cmd == "eval" => metrics(&decode(MODEL)?),
        [cmd, text] if cmd == "predict" => println!("{}", classify(&decode(MODEL)?, text)),
        _ => return Err("Uso: ciatto-nano-intent train ARQUIVO | eval | predict \"frase\"".into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_is_identical_and_splits_are_disjoint() {
        assert_eq!(encode(&train()), MODEL);
        let seen: BTreeSet<_> = rows(TRAIN).map(|(_, _, text)| tokens(text)).collect();
        assert!(rows(EVAL).all(|(_, _, text)| !seen.contains(&tokens(text))));
    }
    #[test]
    fn validates_artifact_and_abstains() {
        assert!(decode("junk").is_err());
        assert!(decode(HEADER).is_err());
        let m = decode(MODEL).unwrap();
        assert_eq!(classify(&m, "me diga o status da fila"), "queue_status");
        assert_eq!(classify(&m, "please open the manual"), "open_manual");
        assert_eq!(classify(&m, "muestra la cola y contacta soporte"), UNKNOWN);
        assert_eq!(classify(&m, "support?"), UNKNOWN);
        assert_eq!(classify(&m, &"x".repeat(4097)), UNKNOWN);
    }
}
