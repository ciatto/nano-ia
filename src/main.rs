//! Synthetic exact-match demo; not a trained model.
use std::process::ExitCode;

fn normalize(text: &str) -> String {
    let text = text.to_lowercase();
    text.trim_matches(|c: char| !c.is_alphanumeric())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn classify(text: &str) -> &'static str {
    match normalize(text).as_str() {
        "status da fila" | "queue status" | "estado de la cola" => "queue_status",
        "abrir o manual" | "open the manual" | "abrir el manual" => "open_manual",
        _ => "unknown",
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(text) = args.next().and_then(|value| value.into_string().ok()) else {
        eprintln!("Uso: nano-ia-demo \"uma frase\"");
        return ExitCode::from(2);
    };
    if args.next().is_some() {
        eprintln!("Passe a frase inteira como um único argumento.");
        return ExitCode::from(2);
    }
    println!("{}", classify(&text));
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn recognizes_known_examples_in_three_languages() {
        for text in [
            "?? Status   da fila?!",
            "Queue status",
            "¿Estado de la cola?",
        ] {
            assert_eq!(classify(text), "queue_status");
        }
        for text in ["Abrir o manual", "Open the manual", "Abrir el manual"] {
            assert_eq!(classify(text), "open_manual");
        }
    }

    #[test]
    fn rejects_unseen_and_ambiguous_requests() {
        for text in [
            "",
            "    ",
            "fila ou manual?",
            "close the queue",
            "reiniciar todo",
        ] {
            assert_eq!(classify(text), "unknown");
        }
    }
}
