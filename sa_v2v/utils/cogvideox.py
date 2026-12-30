from typing import Optional

from diffusers.models.attention_processor import Attention
import torch
import torch.nn.functional as F

from .feature import *
from .utils import *

def get_control_schedule(temporal_schedule, tfg_schedule):
    tp = temporal_schedule
    tfg = tfg_schedule
    
    control_schedule =\
    [
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 0,1,2,3
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 4,5,6,7
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 8,9,10,11
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 12,13,14,15
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 16,17,18,19
        {'temp': tp, 'tfg':   0}, {'temp': tp, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 20,21,22,23
        {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 24,25,26,27
        {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg': tfg}, {'temp':  0, 'tfg': tfg}, # 28,29,30,31
        {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, # 32,33,34,35
        {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}, # 36,37,38,39
        {'temp':  0, 'tfg':   0}, {'temp':  0, 'tfg':   0}                                                      # 40,41
    ]
    
    return control_schedule

# diffusers.__version__ == 0.35.2
class MyCogVideoXAttnProcessor2_0:
    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("CogVideoXAttnProcessor requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # sav2v-tfg & temporal ---------------------------------------------------------------
        do_temporal_control = attn.t in attn.temporal_schedule
        do_tfg_control      = (attn.t in attn.tfg_schedule) and attn.t<950
        # sav2v-tfg & temporal ----------------------------------------------------------------


        # Shapes in the comments are for the default settings (16 frames, 720x480) with all 4 branches
        # hidden_states.shape: [batch=4, 5400, 3072] / encoder_hidden_states.shape: [4, 226, 3072]

        text_seq_length = encoder_hidden_states.size(1) # 226

        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1) # [4, 5626, 3072]

        batch_size, sequence_length, _ = hidden_states.shape

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        query = attn.to_q(hidden_states) # [4, 5626, 3072]
        key = attn.to_k(hidden_states)   # [4, 5626, 3072]
        value = attn.to_v(hidden_states) # [4, 5626, 3072]
        
        # sav2v-tfg -------------------------------------------------------------------------------------------------
        if do_tfg_control:
            target = "reference" if (attn.t_idx%2)==0 else "subject"
            # key
            key_tfg = key.clone()
            key_tfg = qkv_injection(key_tfg, text_seq_length, batch_order=attn.batch_order, target=target)
            # value
            value_tfg = value.clone()
            value_tfg = qkv_injection(value_tfg, text_seq_length, batch_order=attn.batch_order, target=target)
        # sav2v-tfg --------------------------------------------------------------------------------------------------

        inner_dim = key.shape[-1]          # 3072 = 48*64
        head_dim = inner_dim // attn.heads # head_dim: 64 / inner_dim: 3072 / attn.heads: 48

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if do_tfg_control: key_tfg = key_tfg.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if do_tfg_control: value_tfg = value_tfg.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
            if do_tfg_control: key_tfg = attn.norm_k(key_tfg)

        # Apply RoPE if needed
        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb
            query[:, :, text_seq_length:] = apply_rotary_emb(query[:, :, text_seq_length:], image_rotary_emb)
            if not attn.is_cross_attention:
                key[:, :, text_seq_length:] = apply_rotary_emb(key[:, :, text_seq_length:], image_rotary_emb)
                if do_tfg_control: key_tfg[:, :, text_seq_length:] = apply_rotary_emb(key_tfg[:, :, text_seq_length:], image_rotary_emb) 
        

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        # sav2v-tfg -----------------------------------------------------------------------------------------------------------------
        if do_tfg_control:
            hidden_states_tfg = F.scaled_dot_product_attention(
                query, key_tfg, value_tfg, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )

            # Interpolate inside the target mask and keep the generated features outside (Eq. 7, 8)
            c = 0.5 * (attn.reference_mask if target == "reference" else attn.subject_mask)
            hidden_states[:, :, text_seq_length:] = c * hidden_states_tfg[:, :, text_seq_length:] +\
                                                    (1 - c) * hidden_states[:, :, text_seq_length:]
        # sav2v-tfg -----------------------------------------------------------------------------------------------------------------

        # sav2v-temporal attn --------------------------------------------------------------------------------------------------------
        if do_temporal_control:
            temporal_feature = get_temporal_feature(
                query, key, value, text_seq_length, attn.num_frames, batch_order=attn.batch_order
            )
            hidden_states = stochastic_injection(
                hidden_states, temporal_feature, text_seq_length, batch_order=attn.batch_order
            )
        # sav2v-temporal attn --------------------------------------------------------------------------------------------------------

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        encoder_hidden_states, hidden_states = hidden_states.split(
            [text_seq_length, hidden_states.size(1) - text_seq_length], dim=1
        )
        return hidden_states, encoder_hidden_states

def register_control(model, timesteps,control_schedule,  # temporal, tfg
):  
    # Assume timesteps in reverse order (T -> 0)
    for i, block in enumerate(model.transformer.transformer_blocks): # 42 blocks in CogVideoX-5B
        # 3D Full attention
        attention = block.attn1
        attention.temporal_schedule = get_schedule(
            timesteps, control_schedule[i]['temp']
        )
        attention.tfg_schedule = get_schedule(
            timesteps, control_schedule[i]['tfg']
        )
        attention.processor = MyCogVideoXAttnProcessor2_0()

def register_attr(model, t, t_idx, batch_order, num_frames, reference_mask, subject_mask):
    for block in model.transformer.transformer_blocks: # 42 blocks in CogVideoX-5B
        # 3D Full attention
        block.attn1.t = t
        block.attn1.t_idx = t_idx
        block.attn1.batch_order = batch_order
        block.attn1.num_frames = num_frames
        block.attn1.reference_mask = reference_mask
        block.attn1.subject_mask = subject_mask
