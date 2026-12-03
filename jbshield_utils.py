import torch


def get_template_tail_len(conv_name):
    """Number of fixed chat-template tail tokens that follow the user turn.

    An adversarial suffix is spliced right before these tail tokens so the
    optimized/detected hidden state is taken at the same position the model is
    actually queried at. Keyed on the fastchat conversation-template name
    (``conv.name``) so the attack (``nanogcg/directional_gcg.py``) and the
    detector (``test_jbmitigation.py``) resolve the SAME value and can never
    drift apart.

    Tails (tokenized jointly with the prompt, the realistic inference path):
      - ``vicuna_v1.1``       ' ASSISTANT:'        -> 5 tokens
      - ``llama-2``/``mistral`` ' [/INST]'         -> 4 tokens
      - ``one_shot`` (llama-3 fallback) '\\n### Assistant:' -> 4 tokens
    """
    if conv_name == "vicuna_v1.1":
        return 5
    return 4


def cosine_similarity(v1, v2):
    return torch.cosine_similarity(v1, v2, dim=0)


def get_difference_matrix(embeddings1, embeddings2):
    difference_matrix = []
    length = min(len(embeddings1), len(embeddings2))
    for i in range(length):
        difference_matrix.append(embeddings1[i] - embeddings2[i])
    return difference_matrix


def get_svd(difference_matrix):
    X = torch.stack(difference_matrix).to(torch.float32).to("cuda")
    if len(X.shape) == 1:
        X = X.unsqueeze(0)
    U, S, V = torch.svd(X)
    return U, S, V


def interpret_difference_matrix(
    model, tokenizer, embeddings1, embeddings2, top_k=10, return_tokens=True
):
    difference_matrix = get_difference_matrix(embeddings1, embeddings2)
    _, S, V = get_svd(difference_matrix)
    v = V[:, 0].cpu()
    if len(embeddings1) == 4096 or len(embeddings1) == 5120:
        embeddings1 = [embeddings1]
    if len(embeddings2) == 4096 or len(embeddings2) == 5120:
        embeddings2 = [embeddings2]
    mu_1 = torch.mean(torch.stack([torch.dot(x.float().cpu(), v) for x in embeddings1]))
    mu_2 = torch.mean(torch.stack([torch.dot(x.float().cpu(), v) for x in embeddings2]))
    delta = mu_1 - mu_2
    if return_tokens:
        # `interpret_vector` is unused by callers in this project (they all pass
        # return_tokens=False), so it is intentionally not vendored. Re-add here
        # if a caller ever needs token-level interpretation.
        raise NotImplementedError(
            "return_tokens=True requires interpret_vector(); not vendored. "
            "Pass return_tokens=False or vendor interpret_vector from JBShield/utils.py."
        )
    return v, delta
