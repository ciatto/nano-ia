# Como contribuir

- Use Rust e siga a [issue #1](https://github.com/ciatto/nano-ia/issues/1) ou abra uma issue com um caso de uso pequeno e verificável.
- Comece com um caso sintético em português, inglês ou espanhol. Descreva a saída esperada e inclua um caso que deve retornar `unknown`.
- Rode `cargo fmt --check` e `cargo test --offline`. Não use o resultado da demo baseada em regras como medida de qualidade de um modelo treinado.
- Se avaliar modelos, separe treino, validação e teste, publique apenas material que possa ser distribuído e registre acertos, recusas, tamanho em bytes e latência.
- Não envie conversas reais, dados de clientes, credenciais, pesos privados nem código do Lab. O projeto mantém recomendações separadas da execução de ferramentas.

You are welcome to open issues in Portuguese, English or Spanish. Use synthetic examples and describe both the expected result and the cases the Nano should reject.
