# Lab 02 - Encoder Transformer em NumPy

Implementação educacional de um **Encoder Transformer** usando apenas NumPy, sem dependências de frameworks de Deep Learning.

## Visão Geral

Este projeto demonstra os componentes fundamentais de um Transformer Encoder:

- **Self-Attention**: Mecanismo de atenção de cabeça única com escalamento apropriado
- **Feed-Forward Network (FFN)**: Rede posicional com camadas lineares e ativação ReLU
- **Layer Normalization**: Normalização de camada numericamente estável
- **Encoder Stack**: Empilhamento de múltiplas camadas de encoder

## Requisitos

- Python 3.7+
- NumPy
- Pandas

## Instalação

```bash
pip install numpy pandas
```

## Uso

Execute o script principal com:

```bash
python encoder_transformer_skeleton.py
```

### Parâmetros Customizáveis

```bash
python encoder_transformer_skeleton.py \
  --sentences "sua frase aqui" "outra frase" \
  --seq-len 10 \
  --d-model 64 \
  --d-ff 256 \
  --n-layers 6 \
  --seed 42
```

**Descrição dos parâmetros:**
- `--sentences`: Lista de frases para processamento (padrão: 2 frases em português)
- `--seq-len`: Comprimento fixo das sequências (padrão: 5)
- `--d-model`: Dimensão do modelo (padrão: 8)
- `--d-ff`: Dimensão interna da FFN (padrão: 16)
- `--n-layers`: Número de camadas do encoder (padrão: 6)
- `--seed`: Seed para reprodutibilidade (padrão: 42)

## Arquitetura

### Passo 1: Preparação dos Dados
- Construção de vocabulário com pandas
- Tokenização e conversão para IDs
- Embedding das sequências

### Passo 2: Self-Attention
- Cálculo de Query, Key e Value
- Scaled Dot-Product Attention
- Softmax normalizado

### Passo 3: Bloco de Encoder
- Self-Attention
- Layer Normalization com conexão residual
- Feed-Forward Network
- Layer Normalization com conexão residual

### Passo 4: Encoder Stack
- Empilhamento de múltiplas camadas
- Propagação progressiva através do encoder

## Componentes Principais

### `self_attention_forward(x, w_q, w_k, w_v)`
Implementa Single-Head Self-Attention com:
- Projeção para Query (Q), Key (K) e Value (V)
- Scaled Dot-Product: softmax(QK^T/√d_k)V

### `feed_forward_forward(x, w1, b1, w2, b2)`
Rede feed-forward posicional:
- Camada 1: D → D_ff com ReLU
- Camada 2: D_ff → D

### `encoder_layer_forward(x, params)`
Bloco completo do encoder com:
- Self-Attention
- Add & Norm (residual + layer norm)
- FFN
- Add & Norm

### `layer_norm(x, eps)`
Layer Normalization numericamente estável

### `softmax(x, axis)`
Softmax numericamente estável com shift para evitar overflow

## Saída Esperada

O script imprime:
- Formato do vocabulário e embeddings
- Formas das matrizes em cada etapa
- Mapas de atenção para cada camada
- Saída final do encoder

## Estrutura de Código

```
encoder_transformer_skeleton.py
├── Funções de Ativação
│   ├── softmax()
│   ├── layer_norm()
│   └── relu()
├── Componentes do Transformer
│   ├── self_attention_forward()
│   ├── feed_forward_forward()
│   └── encoder_layer_forward()
├── Processamento de Dados
│   ├── build_vocab()
│   ├── sentences_to_ids()
│   └── init_encoder_params()
└── Função Principal
    └── main()
```

## Notas Educacionais

- Este é um esqueleto **apenas para forward pass** (sem backpropagation)
- Usa inicialização simples (Gaussian) em vez de técnicas avançadas
- Single-head attention (não multi-head)
- Sem positional encoding implementado explicitamente
- Ideal para aprender os conceitos fundamentais do Transformer

## Referências

- Vaswani et al. (2017) - "Attention Is All You Need"
- Este código é uma adaptação educacional para fins de aprendizado

---

**Autor**: Laboratório de Deep Learning
**Data**: 2026
