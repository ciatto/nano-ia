# CIATTO Nano IAs

Família de modelos pequenos e especializados para execução local. Cada modelo tem sua própria função, versão, pesos e executável em Rust.

| Modelo | Função | Versão |
|---|---|---|
| [Nano Intent](models/intent/0.1.0/MODEL_CARD.md) | Classificar pedidos curtos em português, inglês e espanhol, com opção de recusar desconhecidos | 0.1.0 experimental |

## Teste o modelo treinado

```sh
cd models/intent/0.1.0
cargo test --offline
cargo run --offline --quiet -- predict 'qual a minha posição na fila de tarefas'
cargo run --offline --quiet -- eval
```

O Nano Intent usa apenas exemplos sintéticos novos. [Baixe os pesos](models/intent/0.1.0/model/ciatto-nano-intent-0.1.0.tsv) (1.733 bytes) ou veja na ficha como reproduzir o treinamento byte a byte. Ainda é pesquisa, sem validação em tráfego real e sem implantação em produção.

A demo de regras da raiz (`cargo run --offline -- 'status da fila'`) permanece como referência simples, não como modelo treinado. Nenhum código, dado ou peso privado do Ciatto Lab é incluído neste repositório.

## Contribua

Leia o [guia de contribuição](CONTRIBUTING.md) e comece pela [issue #1](https://github.com/ciatto/nano-ia/issues/1). A licença formal de redistribuição do repositório ainda será definida.
