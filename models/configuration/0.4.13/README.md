# Nano Configuração 0.4.13 — Rust First

Pesquisa experimental de configuração local em PT/EN/ES. Mantém escolha e confirmação separadas; não executa ferramentas nem altera sistemas externos. Não é um LLM conversacional de propósito geral.

## Modelos

- [Configuração INT4](model/configuration-int4.nano): 13.490 bytes, SHA-256 4679f55a20f976eff238648581810ce8dc1e932d51c779c91249408e00e8a4a2.
- [FAQ INT4](model/faq-router-int4.nano): 13.585 bytes, SHA-256 9f0aba264bf2d7a0ec33e2b2094be9c50d566e1bb2ba98264aba44dddc5ac284.
- [Conhecimento FAQ](model/faq-knowledge.json): 595 bytes, SHA-256 eafffbff790a89acc67f603c40e15ccc1168247511f669a380659507375de2b4.

Total 27.670 bytes de pesos e tabela, não inclui executável, política nem dependências. O INT4 de referência foi treinado em Rust (0.4.10 refine); 0.4.13 é a evolução da sessão com os mesmos pesos. A crate preserva a versão original 0.4.9 no Cargo.toml; não é release publicada no crates.io.

## Pacotes completos

| Arquivo | Conteúdo | SHA-256 |
|---|---|---|
| [replay.tar.gz](artifacts/replay.tar.gz) | 20 fixtures e artefatos para avaliação | 58b261bb9ce04ea150a9a199fb4452099c7aa7f406b2613911de0b6390177785 |
| [history.tar.gz](artifacts/history.tar.gz) | 57 arquivos de experimentos históricos, pesos e dados sintéticos | e499d2251ec3d6645590fc7d98cc2c7900155ca6ac3138975dcef61ce2e89680 |
| [rust-checkpoints.tar.gz](artifacts/rust-checkpoints.tar.gz) | 3 checkpoints de pesos selecionados (sem estado AdamW) | dd08b899586469b65f73c228970e43857290e05be6d73241f3c7d8e13d9431a0 |
| [early-models.tar.gz](artifacts/early-models.tar.gz) | 5 pesos CIATTO1 das rodadas 0.1–0.4.1 e decoder JSON histórico | 8b45ef5581392637978b1ba38105790a95cc7874762d8ea1db8b74883b2f23a9 |

Os três primeiros pacotes somam 80 arquivos, 28 artefatos .nano e três checkpoints Rust; o quarto acrescenta cinco versões históricas de pesos (há duplicação de conteúdo com a referência anterior) e um decoder. Não se afirma que sejam 33 modelos únicos ou todos compatíveis com o loader MLP. GRU, Transformer, FastText, decoder e demais candidatos arquivados não são produtos promovidos. Checkpoints legados Python/Pickle, executáveis locais, logs privados e infraestrutura não são distribuídos. Pesos de campanhas grandes não retidos não podem ser recuperados destes arquivos.

## Executar e reproduzir

Rust 1.100.1 no Mac arm64 foi usado para os experimentos. Em máquina com as dependências do Cargo.lock em cache:

```sh
cargo test --offline --locked
cargo clippy --offline --locked --all-targets -- -D warnings
ROOT="$(mktemp -d)"
tar -xzf artifacts/replay.tar.gz -C "$ROOT"
mkdir "$ROOT/round0413-rust"
cargo run --offline --locked --release --bin guided_eval -- "$ROOT"
```

Este replay foi executado com sucesso sobre uma extração nova do pacote. Confira [recibo](evidence/public-bundle-replay.json). São 603 casos históricos sintéticos, 140/312 válidos reconhecidos diretamente, 105 recuperados por oferta automática e seleção simulada, 67 por solicitação manual e seleção simulada, 291/291 desconhecidos sem sugestão escolhida. 51 desconhecidos recebem opções neutras. Não confundir recuperação assistida por oráculo com acurácia neural independente. Nenhuma ação externa.

Para verificar todos os 80 arquivos, extraia replay, history e rust-checkpoints em um diretório novo separado e execute `shasum -a 256 -c /caminho/para/artifacts/SHA256SUMS` nele. O pacote early-models inclui seu manifesto próprio. Para executar o replay use somente replay.tar.gz, pois history contém relatórios originais que o avaliador não sobrescreve.

Treinamento experimental:

```sh
cargo run --offline --locked --release --bin train -- "$ROOT" "$ROOT/new-scratch"
cargo run --offline --locked --release --bin train -- "$ROOT" "$ROOT/new-refine" refine
cargo run --offline --locked --release --bin train -- "$ROOT" "$ROOT/new-extend" extend
```

Os avaliadores fixos de campanhas anteriores exigem os recibos originais, não os de reexecuções arbitrárias. A avaliação não é homologação independente nem garantia de latência. Pesos experimentais não autorizam ações. Os dados são sintéticos. O export substitui apenas dois caminhos absolutos locais em uma fixture de paridade por caminhos relativos, preservando previsões e valores. A licença formal de redistribuição ainda está pendente.
