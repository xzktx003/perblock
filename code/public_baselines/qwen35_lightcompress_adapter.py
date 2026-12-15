"""LightCompress model adapter for Qwen3.5's mixed-attention text backbone.

The adapter keeps every dense projection quantizable while treating the
depthwise Conv1d and recurrent state tensors as residual high-precision
parameters.  It is intentionally imported by the local bootstrap entrypoint;
the pinned upstream checkout itself is not modified.
"""

from __future__ import annotations

from llmc.models.base_model import BaseModel
from llmc.utils.registry_factory import MODEL_REGISTRY


@MODEL_REGISTRY
class Qwen3_5(BaseModel):
    def __init__(self, config, device_map=None, use_cache=False):
        super().__init__(config, device_map, use_cache)
        # LightCompress's blockwise quantizers expect the model config itself
        # to expose language-model fields such as ``hidden_size``.  In current
        # Transformers, Qwen3.5 keeps those fields under ``text_config`` on the
        # multimodal root config.  The HF model has already been constructed
        # from the root config above, so exposing the text config here preserves
        # model loading while giving quantizers the architecture they operate on.
        self.model_config = self.resolve_text_config(self.model_config)

    @staticmethod
    def resolve_text_config(config):
        text_config = getattr(config, "text_config", None)
        if text_config is None:
            raise ValueError("Qwen3.5 LightCompress adapter requires a text_config")
        return text_config

    def find_blocks(self):
        self.blocks = self.model.model.layers

    def find_embed_layers(self):
        self.embed_tokens = self.model.model.embed_tokens
        self.rotary_emb = self.model.model.rotary_emb

    def find_block_name(self):
        self.block_name_prefix = "model.layers"

    def get_embed_layers(self):
        return [self.embed_tokens]

    def get_head_layers(self):
        return [self.model.lm_head]

    def get_pre_head_layernorm_layers(self):
        return [self.model.model.norm]

    def get_layers_except_blocks(self):
        return [
            self.embed_tokens,
            self.rotary_emb,
            self.model.model.norm,
            self.model.lm_head,
        ]

    def get_attention_rotary_layers(self):
        return [self.rotary_emb]

    def get_attn_in_block(self, block):
        if hasattr(block, "self_attn"):
            return {"self_attn": block.self_attn}
        return {"linear_attn": block.linear_attn}

    def get_layernorms_in_block(self, block):
        return {
            "input_layernorm": block.input_layernorm,
            "post_attention_layernorm": block.post_attention_layernorm,
        }

    def get_num_attention_heads(self):
        text_config = getattr(self.model.config, "text_config", self.model.config)
        return int(text_config.num_attention_heads)

    def skip_layer_name(self):
        return ["lm_head"]

    def has_bias(self):
        text_config = getattr(self.model.config, "text_config", self.model.config)
        return bool(getattr(text_config, "attention_bias", False))

    def get_subsets_in_block(self, block):
        if hasattr(block, "self_attn"):
            attention = [
                {
                    "layers": {
                        "self_attn.q_proj": block.self_attn.q_proj,
                        "self_attn.k_proj": block.self_attn.k_proj,
                        "self_attn.v_proj": block.self_attn.v_proj,
                    },
                    "prev_op": [block.input_layernorm],
                    "input": ["self_attn.q_proj"],
                    "inspect": block.self_attn,
                    "has_kwargs": True,
                },
                {
                    "layers": {"self_attn.o_proj": block.self_attn.o_proj},
                    "prev_op": [block.self_attn.v_proj],
                    "input": ["self_attn.o_proj"],
                    "inspect": block.self_attn.o_proj,
                    "has_kwargs": False,
                },
            ]
        else:
            linear_attn = block.linear_attn
            attention = [
                {
                    "layers": {
                        "linear_attn.in_proj_qkv": linear_attn.in_proj_qkv,
                        "linear_attn.in_proj_z": linear_attn.in_proj_z,
                        "linear_attn.in_proj_a": linear_attn.in_proj_a,
                        "linear_attn.in_proj_b": linear_attn.in_proj_b,
                    },
                    "prev_op": [block.input_layernorm],
                    "input": ["linear_attn.in_proj_qkv"],
                    "inspect": linear_attn,
                    "has_kwargs": True,
                    # Recurrent state is disabled during calibration; only the
                    # attention mask needs forwarding to the GatedDeltaNet.
                    "sub_keys": {"attention_mask": "attention_mask"},
                },
                {
                    "layers": {"linear_attn.out_proj": linear_attn.out_proj},
                    # RMSNormGated also consumes a gate tensor and is not an
                    # algebraically valid AWQ/TesseraQ affine predecessor.
                    "prev_op": [None],
                    "input": ["linear_attn.out_proj"],
                    "inspect": linear_attn.out_proj,
                    "has_kwargs": False,
                    "do_trans": False,
                },
            ]

        mlp = [
            {
                "layers": {
                    "mlp.gate_proj": block.mlp.gate_proj,
                    "mlp.up_proj": block.mlp.up_proj,
                },
                "prev_op": [block.post_attention_layernorm],
                "input": ["mlp.gate_proj"],
                "inspect": block.mlp,
                "has_kwargs": False,
                "is_mlp": True,
            },
            {
                "layers": {"mlp.down_proj": block.mlp.down_proj},
                "prev_op": [block.mlp.up_proj],
                "input": ["mlp.down_proj"],
                "inspect": block.mlp.down_proj,
                "has_kwargs": False,
                "is_mlp": True,
            },
        ]
        return attention + mlp
