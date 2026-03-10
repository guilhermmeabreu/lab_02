import numpy as np
import pandas as pd
import argparse


def softmax(x, axis=-1):
    """Softmax numericamente estavel ao longo do eixo informado."""
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def layer_norm(x, eps=1e-5):
    """LayerNorm manual sem parametros treinaveis (gamma/beta)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def relu(x):
    return np.maximum(0, x)


def self_attention_forward(x, w_q, w_k, w_v):
    """
    Single-head self-attention (forward apenas).

    x:   (B, L, D)
    w_*: (D, D)
    """
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v

    d_k = q.shape[-1]
    scores = q @ np.transpose(k, (0, 2, 1))
    scores = scores / np.sqrt(d_k)

    attn_weights = softmax(scores, axis=-1)
    attn_out = attn_weights @ v

    return q, k, v, scores, attn_weights, attn_out


def feed_forward_forward(x, w1, b1, w2, b2):
    """
    FFN posicional:
    x -> Linear(D, D_ff) -> ReLU -> Linear(D_ff, D)
    """
    h = x @ w1 + b1
    h = relu(h)
    out = h @ w2 + b2
    return out


def encoder_layer_forward(x, params):
    """
    Um bloco de encoder:
    X_att = SelfAttention(X)
    X_norm1 = LayerNorm(X + X_att)
    X_ffn = FFN(X_norm1)
    X_out = LayerNorm(X_norm1 + X_ffn)
    """
    _, _, _, _, attn_weights, x_att = self_attention_forward(
        x,
        params["w_q"],
        params["w_k"],
        params["w_v"],
    )

    x_norm1 = layer_norm(x + x_att)
    x_ffn = feed_forward_forward(
        x_norm1,
        params["w1"],
        params["b1"],
        params["w2"],
        params["b2"],
    )
    x_out = layer_norm(x_norm1 + x_ffn)

    return x_out, attn_weights, x_norm1, x_ffn


def build_vocab(sentences):
    """Monta vocabulario simples com pandas e reserva 0 para <PAD>."""
    tokens = [tok for sent in sentences for tok in sent.lower().split()]
    token_series = pd.Series(tokens, name="token")

    freq = (
        token_series.value_counts()
        .rename_axis("token")
        .reset_index(name="freq")
        .sort_values(by=["freq", "token"], ascending=[False, True])
        .reset_index(drop=True)
    )

    vocab = ["<PAD>"] + freq["token"].tolist()
    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}

    return freq, vocab, token_to_id


def sentences_to_ids(sentences, token_to_id, seq_len):
    """Converte frases para IDs com padding/truncamento para comprimento fixo."""
    ids = []
    for sent in sentences:
        seq = [token_to_id.get(tok, 0) for tok in sent.lower().split()]
        seq = seq[:seq_len]
        if len(seq) < seq_len:
            seq += [0] * (seq_len - len(seq))
        ids.append(seq)
    return np.array(ids, dtype=np.int64)


def init_encoder_params(n_layers, d_model, d_ff):
    """Inicializa pesos do encoder (single-head) com escala simples."""
    scale_d = 1.0 / np.sqrt(d_model)
    scale_ff = 1.0 / np.sqrt(d_ff)

    layers = []
    for _ in range(n_layers):
        layer = {
            "w_q": np.random.randn(d_model, d_model) * scale_d,
            "w_k": np.random.randn(d_model, d_model) * scale_d,
            "w_v": np.random.randn(d_model, d_model) * scale_d,
            "w1": np.random.randn(d_model, d_ff) * scale_d,
            "b1": np.zeros((1, 1, d_ff)),
            "w2": np.random.randn(d_ff, d_model) * scale_ff,
            "b2": np.zeros((1, 1, d_model)),
        }
        layers.append(layer)
    return layers


def print_shape(name, arr):
    print(f"{name}: {arr.shape}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Forward pass didatico de Encoder Transformer (NumPy)."
    )
    parser.add_argument(
        "--sentences",
        nargs="+",
        default=[
            "eu gosto de estudar transformers",
            "transformers usam atencao no encoder",
        ],
        help="Lista de frases (entre aspas) para compor o batch.",
    )
    parser.add_argument("--seq-len", type=int, default=5, help="Comprimento da sequencia.")
    parser.add_argument("--d-model", type=int, default=8, help="Dimensao do modelo.")
    parser.add_argument("--d-ff", type=int, default=16, help="Dimensao interna da FFN.")
    parser.add_argument("--n-layers", type=int, default=6, help="Numero de camadas do encoder.")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reprodutibilidade.")
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    # Hiperparametros do esqueleto.
    seq_len = args.seq_len
    d_model = args.d_model
    d_ff = args.d_ff
    n_layers = args.n_layers

    # -----------------------------
    # [PASSO 1] Preparacao dos dados
    # -----------------------------
    print("\n[PASSO 1] Preparacao dos dados")

    sentences = args.sentences
    batch_size = len(sentences)

    vocab_df, vocab, token_to_id = build_vocab(sentences)
    token_ids = sentences_to_ids(sentences, token_to_id, seq_len=seq_len)

    vocab_size = len(vocab)
    e = np.random.randn(vocab_size, d_model)
    x = e[token_ids]

    print_shape("vocab_df", vocab_df.values)
    print(f"batch_size: {batch_size}")
    print_shape("token_ids", token_ids)
    print_shape("E", e)
    print_shape("X", x)

    # ---------------------------------------------------
    # [PASSO 2] Scaled Dot-Product Attention (demonstracao)
    # ---------------------------------------------------
    print("\n[PASSO 2] Scaled Dot-Product Attention (manual)")

    w_q_demo = np.random.randn(d_model, d_model) / np.sqrt(d_model)
    w_k_demo = np.random.randn(d_model, d_model) / np.sqrt(d_model)
    w_v_demo = np.random.randn(d_model, d_model) / np.sqrt(d_model)

    q, k, v, scores, attn_weights, attn_out = self_attention_forward(
        x, w_q_demo, w_k_demo, w_v_demo
    )

    print_shape("Q", q)
    print_shape("K", k)
    print_shape("V", v)
    print_shape("scores", scores)
    print_shape("attn_weights", attn_weights)
    print_shape("attn_out", attn_out)

    # --------------------------------------
    # [PASSO 3] Bloco do Encoder (1 camada)
    # --------------------------------------
    print("\n[PASSO 3] Bloco do Encoder")

    one_layer_params = init_encoder_params(n_layers=1, d_model=d_model, d_ff=d_ff)[0]
    x_out_demo, _, x_norm1, x_ffn = encoder_layer_forward(x, one_layer_params)

    print_shape("X_norm1", x_norm1)
    print_shape("X_ffn", x_ffn)
    print_shape("X_out_demo", x_out_demo)

    # ---------------------------------
    # [PASSO 4] Empilhamento de 6 camadas
    # ---------------------------------
    print("\n[PASSO 4] Empilhamento de 6 camadas")

    encoder_params = init_encoder_params(n_layers=n_layers, d_model=d_model, d_ff=d_ff)

    x_enc = x.copy()
    all_attn_maps = []
    for layer_idx in range(n_layers):
        x_enc, attn_map, _, _ = encoder_layer_forward(x_enc, encoder_params[layer_idx])
        all_attn_maps.append(attn_map)

    print_shape("X_enc_final", x_enc)
    print(f"Numero de mapas de atencao: {len(all_attn_maps)}")
    print_shape("attn_map_layer_1", all_attn_maps[0])


if __name__ == "__main__":
    main()
