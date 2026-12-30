import torch
import torch.nn.functional as F

from .utils import batch_dict_to_tensor, batch_tensor_to_dict


def get_schedule(timesteps, schedule):
    end = round(len(timesteps) * schedule)
    return timesteps[:end]


def qkv_injection(features, text_seq_length, batch_order, target):
    # Replace the video tokens of the generation branch with those of the target branch
    assert features.shape[0] % len(batch_order) == 0
    features_dict = batch_tensor_to_dict(features, batch_order)
    features_dict["cond"][:, text_seq_length:] = features_dict[f"{target}_cond"][:, text_seq_length:]
    return batch_dict_to_tensor(features_dict, batch_order)


def get_temporal_feature(query, key, value, text_seq_length, num_frames, batch_order):
    """Temporal guidance feature h_temp^ref of the video tokens (Eq. 3).

    Intra-frame attention comes from the generation branch and inter-frame attention from the
    reference branch. Attention to the text tokens, which Eq. 3 leaves out, is kept from the
    generation branch.

    query, key, value: [batch, heads, text + video tokens, head_dim]
    """
    q_gen, k_gen, v_gen = (batch_tensor_to_dict(x, batch_order)["cond"] for x in (query, key, value))
    q_ref, k_ref, v_ref = (batch_tensor_to_dict(x, batch_order)["reference_cond"] for x in (query, key, value))
    frame_seq_length = (query.size(2) - text_seq_length) // num_frames

    features = []
    for i in range(num_frames):
        start = text_seq_length + i * frame_seq_length
        frame = slice(start, start + frame_seq_length)

        # Zeroing values selects blocks of the attention matrix after the softmax,
        # without having to compute the matrix explicitly
        v_spat = torch.zeros_like(v_gen)
        v_spat[:, :, :text_seq_length] = v_gen[:, :, :text_seq_length]
        v_spat[:, :, frame] = v_gen[:, :, frame]

        v_temp = v_ref.clone()
        v_temp[:, :, :text_seq_length] = 0
        v_temp[:, :, frame] = 0

        features.append(
            F.scaled_dot_product_attention(q_gen[:, :, frame], k_gen, v_spat)
            + F.scaled_dot_product_attention(q_ref[:, :, frame], k_ref, v_temp)
        )
    return torch.cat(features, dim=2)


def stochastic_injection(features, injected, text_seq_length, batch_order, p=0.7):
    # Replace each element of the generated video tokens with probability p (Eq. 4)
    features_dict = batch_tensor_to_dict(features, batch_order)
    generated = features_dict["cond"][:, :, text_seq_length:]
    mask = torch.rand_like(generated, dtype=torch.float) < p
    features_dict["cond"][:, :, text_seq_length:] = torch.where(mask, injected, generated)
    return batch_dict_to_tensor(features_dict, batch_order)
