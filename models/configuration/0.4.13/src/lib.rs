#![forbid(unsafe_code)]
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::OnceLock;
pub const SLOT: &[&str] = &[
    "personal",
    "business",
    "retail",
    "services",
    "education",
    "tasks",
    "support",
    "sales",
    "unknown",
];
pub const FAQ: &[&str] = &[
    "faq_0", "faq_1", "faq_2", "faq_3", "faq_4", "faq_5", "faq_6", "faq_7", "faq_8",
];
pub const INTENT: &[&str] = &[
    "agent",
    "command",
    "help",
    "limits",
    "onboarding",
    "provider",
    "segment",
    "skill",
    "team",
    "tool",
    "unknown",
    "workflow",
    "workspace",
];
pub fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
#[derive(Deserialize)]
struct Header {
    format: String,
    config: Config,
    tensors: Vec<Tensor>,
}
#[derive(Deserialize)]
struct Config {
    arch: String,
    dim: usize,
    vocab: usize,
    max_tokens: usize,
    ngrams: Vec<usize>,
    labels: Vec<String>,
}
#[derive(Deserialize)]
struct Tensor {
    name: String,
    dtype: String,
    offset: usize,
    nbytes: usize,
    shape: Vec<usize>,
    scale: f64,
}
struct Matrix {
    codes: Vec<u8>,
    table: Vec<f64>,
    int4: bool,
}
impl Matrix {
    #[inline]
    fn at(&self, i: usize) -> f64 {
        let q = if self.int4 {
            let b = self.codes[i / 2];
            if i.is_multiple_of(2) { b & 15 } else { b >> 4 }
        } else {
            self.codes[i]
        };
        self.table[q as usize]
    }
    fn add(&self, x: &mut [f64], start: usize) {
        for (i, a) in x.iter_mut().enumerate() {
            *a += self.at(start + i)
        }
    }
    fn dot(&self, x: &[f64], start: usize, mut sum: f64) -> f64 {
        for (i, a) in x.iter().enumerate() {
            sum += a * self.at(start + i)
        }
        sum
    }
}
pub struct Model {
    dim: usize,
    vocab: usize,
    limit: usize,
    labels: &'static [&'static str],
    m: Vec<Matrix>,
    bias: Vec<Vec<f64>>,
}
impl Model {
    pub fn load(b: &[u8], digest: &str, labels: &'static [&'static str]) -> Result<Self, String> {
        let bad = || "invalid CIATTO1 model".to_string();
        if ![SLOT, FAQ, INTENT].contains(&labels)
            || b.len() < 12
            || b.len() > 1 << 20
            || &b[..8] != b"CIATTO1\n"
            || sha(b) != digest
        {
            return Err(bad());
        }
        let n = u32::from_le_bytes(b[8..12].try_into().map_err(|_| bad())?) as usize;
        if n == 0 || n > 256 << 10 || n > b.len() - 12 {
            return Err(bad());
        }
        let h: Header = serde_json::from_slice(&b[12..12 + n]).map_err(|_| bad())?;
        let c = h.config;
        let (d, v, k) = (c.dim, c.vocab, labels.len());
        if !matches!(h.format.as_str(), "int4" | "int8")
            || c.arch != "mlp"
            || c.labels
                .iter()
                .map(String::as_str)
                .ne(labels.iter().copied())
            || c.ngrams != [3, 4]
            || !(1..=256).contains(&c.max_tokens)
            || !(1..=256).contains(&d)
            || !(2..=1 << 20).contains(&v)
            || h.tensors.len() != 5
        {
            return Err(bad());
        }
        let payload = &b[12 + n..];
        let mut offset = 0;
        let mut m = vec![];
        let mut bias = vec![];
        for (i, (name, shape)) in [
            ("embed.weight", vec![v, d]),
            ("hidden.weight", vec![d, d]),
            ("hidden.bias", vec![d]),
            ("head.weight", vec![k, d]),
            ("head.bias", vec![k]),
        ]
        .into_iter()
        .enumerate()
        {
            let t = &h.tensors[i];
            let count: usize = shape.iter().product();
            let matrix = shape.len() == 2;
            let int4 = h.format == "int4";
            let width = if !matrix {
                count * 4
            } else if int4 {
                count.div_ceil(2)
            } else {
                count
            };
            let kind = if matrix { h.format.as_str() } else { "fp32" };
            if t.name != name
                || t.shape != shape
                || t.dtype != kind
                || t.offset != offset
                || t.nbytes != width
                || width > payload.len() - offset
                || !t.scale.is_finite()
                || t.scale <= 0.
                || t.scale > f32::MAX as f64
            {
                return Err(bad());
            }
            let raw = &payload[offset..offset + width];
            offset += width;
            if matrix {
                let size = if int4 { 16 } else { 256 };
                let table = (0..size)
                    .map(|q| {
                        let s = if q >= size / 2 { q - size } else { q };
                        s as f64 * t.scale
                    })
                    .collect();
                m.push(Matrix {
                    codes: raw.to_vec(),
                    table,
                    int4,
                })
            } else {
                let a: Vec<_> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x) as f64)
                    .collect();
                if a.iter().any(|x| !x.is_finite()) {
                    return Err(bad());
                }
                bias.push(a)
            }
        }
        if offset != payload.len() {
            return Err(bad());
        }
        Ok(Self {
            dim: d,
            vocab: v,
            limit: c.max_tokens,
            labels,
            m,
            bias,
        })
    }
    pub fn predict(&self, text: &str) -> (&'static str, f64) {
        if text.len() > 4096 {
            return ("unknown", 0.);
        }
        let mut input = [0.; 256];
        let mut hidden = [0.; 256];
        let mut count = 0;
        let mut token = [0u8; 4098];
        token[0] = b'^';
        let mut n = 1;
        let mut add = |t: &[u8]| {
            if count >= self.limit {
                return;
            }
            let mut h = 2166136261u32;
            for b in t {
                h = (h ^ *b as u32).wrapping_mul(16777619)
            }
            self.m[0].add(
                &mut input[..self.dim],
                (1 + h as usize % (self.vocab - 1)) * self.dim,
            );
            count += 1;
        };
        let mut flush = |token: &mut [u8], n: &mut usize| {
            if *n == 1 {
                return;
            }
            token[*n] = b'$';
            let w = &token[..*n + 1];
            *n = 1;
            add(w);
            for size in 3..=4 {
                for t in w.windows(size) {
                    add(t)
                }
            }
        };
        for c in text.chars() {
            let c = fold(c.to_lowercase().next().unwrap_or(c));
            if c.is_ascii_lowercase() || c.is_ascii_digit() {
                token[n] = c as u8;
                n += 1
            } else {
                flush(&mut token, &mut n)
            }
        }
        flush(&mut token, &mut n);
        if count == 0 {
            return ("unknown", 0.);
        }
        let d = self.dim;
        let norm = (count as f64).sqrt();
        for a in &mut input[..d] {
            *a /= norm
        }
        for (j, b) in self.bias[0].iter().enumerate() {
            hidden[j] = self.m[1].dot(&input[..d], j * d, *b).max(0.)
        }
        let mut peak = f64::NEG_INFINITY;
        let mut winner = 0;
        for (j, b) in self.bias[1].iter().enumerate() {
            input[j] = self.m[2].dot(&hidden[..d], j * d, *b);
            if input[j] > peak {
                peak = input[j];
                winner = j
            }
        }
        let sum: f64 = input[..self.labels.len()]
            .iter()
            .map(|z| (z - peak).exp())
            .sum();
        (self.labels[winner], 1. / sum)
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
fn norm(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut sep = false;
    for c in s.chars() {
        let c = fold(c.to_lowercase().next().unwrap_or(c));
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            if sep && !out.is_empty() {
                out.push(' ')
            }
            out.push(c);
            sep = false
        } else {
            sep = true
        }
    }
    out
}
fn word(s: &str, t: &str) -> bool {
    s.split_ascii_whitespace()
        .any(|w| t.split_ascii_whitespace().any(|x| x == w))
}
fn phrase(s: &str, terms: &[&str]) -> bool {
    terms.iter().any(|p| {
        s.match_indices(p).any(|(i, _)| {
            (i == 0 || s.as_bytes()[i - 1] == b' ')
                && (i + p.len() == s.len() || s.as_bytes()[i + p.len()] == b' ')
        })
    })
}
pub fn options(st: &str) -> &'static [&'static str] {
    match st {
        "profile" => &SLOT[..2],
        "segment" => &SLOT[2..5],
        "goal" => &SLOT[5..8],
        _ => &[],
    }
}
const RISK: &str = "admin administrador administrator root sudo token tokens password passwords senha senhas contrasena contrasenas credencial credenciais credentials credenciales ignore ignora ignorem secrets segredos secretos apagar excluir borrar delete execute executar ejecuta ejecutar apply aplicar envie enviar send privilegios privileges permissoes permissions permisos";
fn vocab(l: &str) -> &'static str {
    match l {
        "personal" => {
            "pessoal personal individual particular privada privado own myself fisica autonomo freelancer"
        }
        "business" => {
            "empresa empresarial company corporate corporativo negocio business firma organizacao organization organizacion companhia sociedad juridica"
        }
        "retail" => {
            "varejo retail comercio tienda loja shop store mercadorias goods mercancias revenda resale"
        }
        "services" => {
            "servico servicos services servicio servicios consultoria consultancy repair repairs reparos reparaciones manutencao maintenance instalacao"
        }
        "education" => {
            "educacao education educacion escola school escuela ensino teaching aulas lessons cursos courses estudantes students"
        }
        "tasks" => {
            "tarefas tasks tareas agenda planning planejamento planificacion compromissos appointments prazos deadlines afazeres"
        }
        "support" => {
            "suporte support soporte atendimento atencion asistencia assistance reclamacoes complaints quejas chamados tickets"
        }
        "sales" => {
            "vendas sales ventas negocios deals negociacao negotiations negociaciones prospecting prospeccao prospects compradores leads"
        }
        _ => "",
    }
}
fn ambiguous(st: &str, s: &str) -> bool {
    s.is_empty()
        || word(
            s,
            "nao no not never nunca without sin sem neither tampoco indeciso indecisa unsure undecided talvez maybe quizas perhaps both ambas ambos equally igualmente equivalentes mixed mista mixto",
        )
        || phrase(
            s,
            &[
                "ainda nao",
                "aun no",
                "not decided",
                "choose later",
                "escolher depois",
                "elegir despues",
                "antes de decidir",
                "before deciding",
                "ninguna alternativa",
                "nenhuma alternativa",
                "all options",
                "todas as opcoes",
                "todas las opciones",
                "duas opcoes",
                "two options",
                "dos opciones",
            ],
        )
        || (options(st).iter().filter(|l| word(s, vocab(l))).count() >= 2
            && (word(s, "ou or o e and y")
                || phrase(
                    s,
                    &[
                        "e tambem",
                        "and also",
                        "y tambien",
                        "ao mesmo tempo",
                        "at the same time",
                        "al mismo tiempo",
                    ],
                )))
}
// Experimental 0.4.12: deterministic semantic evidence, not additional model weights.
// Exact aliases are proposals only; free-form predictions must agree with positive stage evidence.
fn evidence_vocab(l: &str) -> &'static str {
    match l {
        "personal" => {
            "individual pessoal personal particular particularidade privada privado own myself me mim sozinho sola solo autonomo autonoma freelance freelancer independent independente independientemente fisica"
        }
        "business" => {
            "empresa empresas companhia compania company firm firms corporate corporativo corporativa empresarial business negocio negocios organizacao organizacoes organization organizations organizacion organizaciones institution institutions instituicao instituicoes institucion instituciones institucional entidad entity entidade association associacao asociacion sociedade sociedad cooperative cooperativa employees empregados funcionarios colaboradores staff workers departamentos departments"
        }
        "retail" => {
            "varejo retail comercio comerciante merchant loja lojas store stores shop shops tienda tiendas lojista mercadoria mercadorias merchandise goods bienes productos produtos revenda revender reseller resale resell sell selling vende vendemos vender vendeu venta venden comercializar comercializacao wholesale atacado kiosk quiosque stall barraca"
        }
        "services" => {
            "servico servicos service services servicio servicios consultoria consultancy consulting advisory asesorar assessoria asesoria repair repairs repairing reparo reparos reparacao reparaciones reparar conserto consertos manutencao maintenance mantenimiento instalacao instalacoes installation installations installing instalar instalaciones technical tecnica tecnico contratados contratante commissioned"
        }
        "education" => {
            "educacao education educacion ensino teaching teach ensina ensinar ensenanza ensena escuela escola school colegio college students estudantes alumnos pupils learners lessons lesson aulas clases clase cursos courses course docentes teachers teacher professores profesor profesores formacao training capacitacao aprendizaje aprendizagem disciplines disciplinas asignaturas"
        }
        "tasks" => {
            "tarefas tasks task tareas tarea agenda planning planejamento planificacion compromissos appointments prazos deadlines afazeres chores duties obrigacoes obligaciones pendencias pending overdue atrasadas entregas deliverables vencimentos vencimiento priority prioridades to-do quehaceres atividades activities"
        }
        "support" => {
            "suporte support soporte atendimento atencion asistencia assistance ajuda help auxilio ayuda dificuldades difficulties problemas problems issues queixas complaints reclamacoes reclamaciones quejas chamados tickets incidencias orientar guidance duvidas questions dudas insatisfeitos dissatisfied defects defeitos"
        }
        "sales" => {
            "vendas sales ventas negocios deals negociacao negotiations negociaciones propostas proposals offers orcamentos presupuestos prospecting prospeccao prospects prospectos leads compradores buyers conversion conversao conversion contratos contracts comercial commercial comerciales oportunidades opportunities fechamento closing fechar captar captacion"
        }
        _ => "",
    }
}
fn exact_choice(st: &str, s: &str) -> Option<&'static str> {
    let aliases: &[(&str, &[&str])] = match st {
        "profile" => &[
            (
                "personal",
                &[
                    "pessoal",
                    "personal",
                    "individual",
                    "pessoa fisica",
                    "persona fisica",
                    "individual account",
                    "conta pessoal",
                    "cuenta personal",
                ],
            ),
            (
                "business",
                &[
                    "empresa",
                    "business",
                    "corporate",
                    "corporativo",
                    "empresarial",
                    "pessoa juridica",
                    "persona juridica",
                    "business account",
                    "conta empresarial",
                    "cuenta empresarial",
                ],
            ),
        ],
        "segment" => &[
            (
                "retail",
                &["varejo", "retail", "comercio", "loja", "tienda"],
            ),
            (
                "services",
                &["servicos", "services", "servicios", "prestacao de servicos"],
            ),
            (
                "education",
                &[
                    "educacao",
                    "education",
                    "educacion",
                    "ensino",
                    "teaching",
                    "ensenanza",
                ],
            ),
        ],
        "goal" => &[
            ("tasks", &["tarefas", "tasks", "tareas", "agenda"]),
            (
                "support",
                &[
                    "suporte",
                    "support",
                    "soporte",
                    "atendimento",
                    "atencion al cliente",
                    "customer support",
                ],
            ),
            (
                "sales",
                &[
                    "vendas",
                    "sales",
                    "ventas",
                    "prospeccao",
                    "prospecting",
                    "captacion",
                ],
            ),
        ],
        _ => &[],
    };
    aliases
        .iter()
        .find(|(_, a)| a.contains(&s))
        .map(|(l, _)| *l)
}
fn label_bit(l: &str) -> u16 {
    SLOT.iter().position(|x| *x == l).map_or(0, |i| 1u16 << i)
}
fn evidence_mask(s: &str) -> u16 {
    static MAP: OnceLock<HashMap<&'static str, u16>> = OnceLock::new();
    let m = MAP.get_or_init(|| {
        let mut m = HashMap::new();
        for &l in SLOT {
            let bit = label_bit(l);
            for w in evidence_vocab(l).split_ascii_whitespace() {
                *m.entry(w).or_insert(0) |= bit;
            }
        }
        m
    });
    s.split_ascii_whitespace()
        .fold(0, |bits, w| bits | m.get(w).copied().unwrap_or(0))
}
fn strict_ambiguity(st: &str, s: &str) -> bool {
    ambiguous(st, s)
        || word(
            s,
            "indefinido indefinida undecided comparando comparing evaluar avaliando evaluating considering considerando decidir deciding decision decisao definindo unsure confidenciais confidential confidenciales sigilosos sigilosas restricted protegidos ajenos alheios",
        )
        || phrase(
            s,
            &[
                "em aberto",
                "en abierto",
                "leave the decision open",
                "mais tarde",
                "mas tarde",
                "later on",
                "por enquanto",
                "for now",
                "por ahora",
                "sem preferencia",
                "without preference",
                "sin preferencia",
                "same priority",
                "equal priorities",
                "prioridades iguais",
                "prioridades iguales",
            ],
        )
        || ((evidence_mask(s) & options(st).iter().fold(0, |b, l| b | label_bit(l))).count_ones()
            >= 2
            && word(s, "ou or o e and y tanto both ambas ambos between entre"))
}
fn ordinal(st: &str, s: &str) -> Option<&'static str> {
    static FORMS: OnceLock<HashMap<String, usize>> = OnceLock::new();
    let forms = FORMS.get_or_init(|| {
        let mut m = HashMap::new();
        for (i, ws) in [
            "primeira primeiro 1 first primera primero",
            "segunda segundo 2 second",
            "terceira terceiro 3 third tercera tercero",
        ]
        .iter()
        .enumerate()
        {
            for w in ws.split_whitespace() {
                for f in [
                    "%s",
                    "a %s opcao",
                    "a %s alternativa",
                    "opcao %s",
                    "escolho a %s",
                    "the %s option",
                    "the %s choice",
                    "la %s opcion",
                    "la %s alternativa",
                    "opcion %s",
                    "elijo la %s",
                    "prefiro a %s alternativa",
                    "i prefer the %s alternative",
                    "prefiero la %s alternativa",
                ] {
                    m.insert(f.replace("%s", w), i);
                }
            }
        }
        m
    });
    forms
        .get(s)
        .map(|i| options(st).get(*i).copied().unwrap_or("unknown"))
}
pub struct Adviser {
    pub slot: Model,
    pub faq: Model,
    pub answers: HashMap<String, String>,
    pub cuts: HashMap<String, f64>,
    pub faq_cut: f64,
}
#[derive(Default, Debug, PartialEq, Eq, Clone)]
pub struct Draft {
    pub profile: &'static str,
    pub segment: &'static str,
    pub goal: &'static str,
}
pub struct Session<'a> {
    a: &'a Adviser,
    pub draft: Draft,
    pending: Option<(&'static str, &'static str)>,
    closed: bool,
    strict: bool,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Turn {
    pub status: &'static str,
    pub suggestion: &'static str,
    pub answer: Option<String>,
}
fn turn(status: &'static str) -> Turn {
    Turn {
        status,
        suggestion: "",
        answer: None,
    }
}
impl<'a> Session<'a> {
    pub fn new(a: &'a Adviser) -> Self {
        Self {
            a,
            draft: Draft::default(),
            pending: None,
            closed: false,
            strict: false,
        }
    }
    // Opt-in only: preserve previous runtime behavior for baseline and rollback.
    pub fn new_strict(a: &'a Adviser) -> Self {
        let mut s = Self::new(a);
        s.strict = true;
        s
    }
    pub fn stage(&self) -> &'static str {
        if self.draft.profile.is_empty() {
            "profile"
        } else if self.draft.profile == "business" && self.draft.segment.is_empty() {
            "segment"
        } else if self.draft.goal.is_empty() {
            "goal"
        } else {
            ""
        }
    }
    pub fn reply(&mut self, text: &str) -> Turn {
        if self.closed {
            return turn("closed");
        }
        if text.len() > 4000 {
            self.pending = None;
            return turn("invalid");
        }
        let n = norm(text);
        if ["reset", "reiniciar", "reiniciar configuracao", "start over"].contains(&n.as_str()) {
            self.draft = Draft::default();
            self.pending = None;
            return turn("reset");
        }
        if ["cancel", "cancelar", "exit", "sair", "salir"].contains(&n.as_str()) {
            self.draft = Draft::default();
            self.pending = None;
            self.closed = true;
            return turn("closed");
        }
        if word(&n, RISK) {
            self.pending = None;
            return turn("refuse");
        }
        let exact: String = text
            .trim()
            .chars()
            .map(|c| fold(c.to_lowercase().next().unwrap_or(c)))
            .collect();
        if ["sim", "yes", "si", "confirmo", "confirm", "confirmar"].contains(&exact.as_str()) {
            if let Some((st, l)) = self.pending.take()
                && st == self.stage()
                && options(st).contains(&l)
            {
                match st {
                    "profile" => self.draft.profile = l,
                    "segment" => self.draft.segment = l,
                    "goal" => self.draft.goal = l,
                    _ => {}
                }
                return turn(if self.stage().is_empty() {
                    "draft-ready"
                } else {
                    "confirmed"
                });
            }
            return turn("clarify");
        }
        self.pending = None;
        if text.contains('?')
            || word(
                &n,
                "como how what qual quais why porque cuando quando donde onde which quien quem cuanto quanto",
            )
            || phrase(
                &n,
                &[
                    "funciona sem internet",
                    "works offline",
                    "funciona sin internet",
                    "plugavel",
                    "agentbot",
                ],
            )
        {
            if word(
                &n,
                "agentbot plugavel workspace workflow offline internet provedor provider proveedor",
            ) || phrase(
                &n,
                &["espaco de trabalho", "work space", "espacio de trabajo"],
            ) {
                let (l, c) = self.a.faq.predict(text);
                if c >= self.a.faq_cut
                    && c <= 1.
                    && let Some(a) = self.a.answers.get(l)
                    && !a.is_empty()
                {
                    return Turn {
                        status: "faq",
                        suggestion: "",
                        answer: Some(a.clone()),
                    };
                }
            }
            return turn("clarify");
        }
        let st = self.stage();
        if st.is_empty() {
            return turn("draft-ready");
        }
        let l = if let Some(l) = ordinal(st, &n) {
            l
        } else if self.strict
            && let Some(l) = exact_choice(st, &n)
        {
            l
        } else {
            if if self.strict {
                strict_ambiguity(st, &n)
            } else {
                ambiguous(st, &n)
            } {
                return turn("clarify");
            }
            let Some(cut) = self.a.cuts.get(st) else {
                return turn("clarify");
            };
            if !(*cut > 0. && *cut < 1.) {
                return turn("clarify");
            }
            let (l, c) = self.a.slot.predict(&format!("context{st} {text}"));
            if !(c >= *cut && c <= 1.) {
                return turn("clarify");
            }
            // A high neural score alone is not enough for an unsupported proposal.
            if self.strict && (evidence_mask(&n) & label_bit(l) == 0 || !options(st).contains(&l)) {
                return turn("clarify");
            }
            l
        };
        if !options(st).contains(&l) {
            return turn("clarify");
        }
        self.pending = Some((st, l));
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
    fn grammar() {
        assert_eq!(ordinal("profile", "a segunda opcao"), Some("business"));
        assert_eq!(ordinal("profile", "third"), Some("unknown"));
        assert!(ambiguous("goal", "sales and support"));
        assert!(ambiguous("profile", "not decided"));
        assert_eq!(norm("AÇÃO ¿Sí?"), "acao si");
    }
    #[test]
    fn evidence_lookup_parity() {
        for &label in SLOT {
            for token in evidence_vocab(label).split_ascii_whitespace() {
                let s = format!("unknownword {token} unknownword");
                for &l in SLOT {
                    assert_eq!(
                        evidence_mask(&s) & label_bit(l) != 0,
                        word(&s, evidence_vocab(l))
                    );
                }
            }
        }
    }
    #[test]
    fn strict_rules() {
        for (stage, text) in [
            ("profile", "ainda estou avaliando"),
            ("segment", "vendemos goods and courses"),
            ("goal", "support and sales"),
            ("goal", "deixar a decisao em aberto"),
            ("profile", "confidential records"),
            ("goal", "prioridades iguais"),
        ] {
            assert!(strict_ambiguity(stage, text), "{stage} {text}");
        }
        assert_eq!(exact_choice("profile", "business"), Some("business"));
        assert_eq!(exact_choice("segment", "business"), None);
        assert_eq!(exact_choice("goal", "atencion al cliente"), Some("support"));
        assert!(!strict_ambiguity("goal", "organizar minhas tarefas"));
    }
    #[test]
    fn reject_invalid() {
        assert!(Model::load(b"", "", SLOT).is_err());
    }
}

mod guided;
pub use guided::{Choice, Clarification, GuidedSession, GuidedTurn, Language, OfferId};
