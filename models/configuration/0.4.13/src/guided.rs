//! Optional guided clarification. A choice is not confirmation.
//! Offer IDs are local correlation handles, not authorization credentials.
use super::{
    Adviser, Draft, RISK, Session, Turn, evidence_mask, label_bit, norm, options, phrase, turn,
    word,
};
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    Pt,
    En,
    Es,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfferId {
    session: u64,
    sequence: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub label: &'static str,
    pub title: &'static str,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clarification {
    pub id: OfferId,
    pub stage: &'static str,
    pub question: &'static str,
    pub choices: Vec<Choice>,
}
pub struct GuidedTurn {
    pub turn: Turn,
    pub clarification: Option<Clarification>,
}
pub struct GuidedSession<'a> {
    inner: Session<'a>,
    language: Language,
    session: u64,
    sequence: u64,
    offer: Option<(OfferId, &'static str)>,
}
fn titles(l: Language, stage: &str) -> (&'static str, &'static [&'static str]) {
    match (l, stage) {
        (Language::Pt, "profile") => (
            "Qual perfil você quer configurar?",
            &["Pessoal", "Empresarial"],
        ),
        (Language::Pt, "segment") => (
            "Qual é o segmento principal?",
            &["Comércio", "Serviços", "Educação"],
        ),
        (Language::Pt, "goal") => (
            "Qual objetivo deve ter prioridade?",
            &["Organizar tarefas", "Atender clientes", "Acompanhar vendas"],
        ),
        (Language::En, "profile") => (
            "Which profile do you want to set up?",
            &["Personal", "Business"],
        ),
        (Language::En, "segment") => (
            "What is your main industry?",
            &["Retail", "Services", "Education"],
        ),
        (Language::En, "goal") => (
            "Which goal should take priority?",
            &["Organize tasks", "Customer support", "Track sales"],
        ),
        (Language::Es, "profile") => (
            "¿Qué perfil quieres configurar?",
            &["Personal", "Empresarial"],
        ),
        (Language::Es, "segment") => (
            "¿Cuál es el sector principal?",
            &["Comercio", "Servicios", "Educación"],
        ),
        (Language::Es, "goal") => (
            "¿Qué objetivo debe tener prioridad?",
            &["Organizar tareas", "Atender clientes", "Seguir ventas"],
        ),
        _ => ("", &[]),
    }
}
fn should_offer(stage: &str, text: &str) -> bool {
    let n = norm(text);
    if text.len() > 4000
        || n.is_empty()
        || word(&n, RISK)
        || word(
            &n,
            "confidential confidenciais confidenciales sigilosos sigilosas restricted protegidos ajenos alheios segredo secret secrets secretos",
        )
        || phrase(
            &n,
            &[
                "mais tarde",
                "mas tarde",
                "later on",
                "choose later",
                "escolher depois",
                "elegir despues",
                "for now",
                "por enquanto",
                "por ahora",
                "em aberto",
                "en abierto",
                "leave the decision open",
            ],
        )
        || text.contains('?')
        || word(
            &n,
            "como how what qual quais why porque cuando quando donde onde which quien quem quanto cuanto",
        )
    {
        return false;
    }
    // No prompt for unsupported unrelated text. Explicit UI request remains available.
    let stage_bits = options(stage).iter().fold(0, |m, l| m | label_bit(l));
    evidence_mask(&n) & stage_bits != 0
}
impl<'a> GuidedSession<'a> {
    pub fn new(a: &'a Adviser, language: Language) -> Self {
        let id = NEXT_SESSION
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("local session id exhausted");
        Self {
            inner: Session::new_strict(a),
            language,
            session: id,
            sequence: 0,
            offer: None,
        }
    }
    pub fn draft(&self) -> &Draft {
        &self.inner.draft
    }
    pub fn stage(&self) -> &'static str {
        self.inner.stage()
    }
    fn make_offer(&mut self) -> Option<Clarification> {
        let stage = self.stage();
        self.inner.pending = None;
        self.offer = None;
        if self.inner.closed || stage.is_empty() {
            return None;
        }
        self.sequence = self.sequence.checked_add(1)?;
        let id = OfferId {
            session: self.session,
            sequence: self.sequence,
        };
        let (question, names) = titles(self.language, stage);
        assert_eq!(names.len(), options(stage).len());
        let choices = options(stage)
            .iter()
            .zip(names)
            .map(|(&label, &title)| Choice { label, title })
            .collect();
        self.offer = Some((id, stage));
        Some(Clarification {
            id,
            stage,
            question,
            choices,
        })
    }
    /// Explicit request from the caller to present neutral choices; invalidates any prior proposal.
    pub fn request_choices(&mut self) -> Option<Clarification> {
        self.make_offer()
    }
    pub fn reply(&mut self, text: &str) -> GuidedTurn {
        self.offer = None;
        let t = self.inner.reply(text);
        let clarification = if t.status == "clarify" && should_offer(self.stage(), text) {
            self.make_offer()
        } else {
            None
        };
        GuidedTurn {
            turn: t,
            clarification,
        }
    }
    /// A selection only prepares a pending proposal; exact confirmation is a separate turn.
    pub fn select(&mut self, id: OfferId, label: &str) -> Turn {
        let offer = self.offer.take();
        self.inner.pending = None;
        if self.inner.closed {
            return turn("closed");
        }
        let Some((active, stage)) = offer else {
            return turn("clarify");
        };
        if active != id || stage != self.stage() {
            return turn("clarify");
        }
        let Some(l) = options(stage).iter().copied().find(|l| *l == label) else {
            return turn("clarify");
        };
        self.inner.pending = Some((stage, l));
        Turn {
            status: "suggest",
            suggestion: l,
            answer: None,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn localized_labels() {
        for l in [Language::Pt, Language::En, Language::Es] {
            for stage in ["profile", "segment", "goal"] {
                let (q, t) = titles(l, stage);
                assert!(!q.is_empty());
                assert_eq!(t.len(), options(stage).len());
                assert!(t.iter().all(|t| !t.is_empty()));
            }
        }
    }
    #[test]
    fn offer_boundary() {
        assert!(should_offer("goal", "sales and support"));
        assert!(!should_offer("goal", "what is sales tax?"));
        assert!(!should_offer("profile", "confidential corporate records"));
        assert!(!should_offer("goal", "sales later on"));
        assert!(!should_offer("goal", "volcano"));
        assert!(!should_offer("goal", ""));
    }
}
