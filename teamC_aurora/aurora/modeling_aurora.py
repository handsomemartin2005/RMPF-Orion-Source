import random
import os
from typing import Optional, Tuple, Union

import math
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import MoeModelOutputWithPast, MoeCausalLMOutputWithPast

from .configuration_aurora import AuroraConfig
from .flow_loss import FlowLoss
from .weighted_point_loss import sample_weighted_point_loss  # POSITION_WEIGHT_ABLATION
from .modality_connector import ModalityConnector, VisionEncoder, TextEncoder
from .prototype_retriever import PrototypeRetriever
from .ts_generation_mixin import TSGenerationMixin
from .util_functions import resample, Transpose, causal_attention_mask, RoPE_decoder


class AuroraPatchEmbedding(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.proj_layer = nn.Linear(config.token_len, config.hidden_size, bias=False)
        self.token_len = config.token_len
        self.threshold_ratio = config.threshold_ratio
        self.mask_ratio = config.mask_ratio

    def _freq_masking(self, x):
        x_fft = torch.fft.rfft(x, dim=-1)
        x_ifft_list = []
        for ratio in self.threshold_ratio:
            temp = x_fft.clone()
            truncation = int(temp.shape[-1] * ratio)
            if random.random() > self.mask_ratio:
                temp[:, :truncation] = 0
            else:
                temp[:, truncation:] = 0

            x_ifft = torch.fft.irfft(temp, dim=-1)
            x_ifft_list.append(x_ifft)
        x_ifft = torch.stack(x_ifft_list, dim=0)
        return rearrange(x_ifft, 's b l -> (s b) l')

    def _predict(self, x, inference_token_len=48):
        input_length = x.shape[-1]
        padding_length = (inference_token_len - (input_length %
                                                 inference_token_len)) % inference_token_len
        x = F.pad(x, (padding_length, 0))
        x = x.unfold(dimension=-1, size=inference_token_len,
                     step=inference_token_len)

        resampled_weight = resample(old=self.proj_layer.weight.data, new_patch_len=inference_token_len)

        output = F.linear(x, resampled_weight)

        return output, None

    def forward(self, x, inference_token_len=48):
        if not self.training:
            return self._predict(x, inference_token_len)

        input_length = x.shape[-1]
        padding_length = (self.token_len - (input_length %
                                            self.token_len)) % self.token_len
        x = F.pad(x, (padding_length, 0))

        x_masked = self._freq_masking(x)

        x_origin = x.unfold(dimension=-1, size=self.token_len,
                            step=self.token_len)
        output_origin = self.proj_layer(x_origin)

        x_masked = x_masked.unfold(dimension=-1, size=self.token_len,
                                   step=self.token_len)
        output_masked = self.proj_layer(x_masked)

        return output_origin, output_masked


class AuroraAttention(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.hidden_size = config.hidden_size

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        self.dropout = config.dropout_rate

    def _shape(self, tensor, seq_len, bsz):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        rope: bool = False,
    ):
        bsz, q_len, _ = hidden_states.size()

        if key_value_states is None:
            key_value_states = hidden_states

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(key_value_states)
        value_states = self.v_proj(key_value_states)

        query_states = self._shape(query_states, q_len, bsz)
        key_states = self._shape(key_states, key_states.shape[1], bsz)
        value_states = self._shape(value_states, value_states.shape[1], bsz)

        if rope:
            query_states, key_states = RoPE_decoder(
                query_states, key_states,
            )

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class AuroraMLP(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class AuroraDecoderLayer(nn.Module):
    def __init__(self, config: AuroraConfig, is_causal=False):
        super().__init__()
        self.self_attn = AuroraAttention(config)
        self.cross_attn = AuroraAttention(config)
        self.mlp = AuroraMLP(config)
        self.is_causal = is_causal
        self.use_cache = getattr(config, "use_cache", False)

        if config.norm_mode == 'batch':
            self.norm1 = nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(config.hidden_size),
                Transpose(1, 2)
            )
            self.norm2 = nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(config.hidden_size),
                Transpose(1, 2)
            )
            self.norm3 = nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(config.hidden_size),
                Transpose(1, 2)
            )
        else:
            self.norm1 = nn.LayerNorm(config.hidden_size)
            self.norm2 = nn.LayerNorm(config.hidden_size)
            self.norm3 = nn.LayerNorm(config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
    ):
        residual = hidden_states

        x_attn = residual + self.norm1(hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=x_attn,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            past_key_value=past_key_value,
            use_cache=use_cache,
            position_ids=position_ids,
            rope=self.is_causal
        )
        hidden_states = residual + hidden_states

        if encoder_hidden_states is not None:
            residual = hidden_states
            x_attn = residual + self.norm2(hidden_states)

            hidden_states, cross_attn_weights, _ = self.cross_attn(
                hidden_states=x_attn,
                key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                output_attentions=output_attentions,
            )
            hidden_states = residual + hidden_states
        else:
            cross_attn_weights = None

        residual = hidden_states
        x_mlp = residual + self.norm3(hidden_states)
        hidden_states = self.mlp(x_mlp)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights, cross_attn_weights)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


class AuroraModel(PreTrainedModel):
    config_class = AuroraConfig
    base_model_prefix = "model"

    def __init__(self, config: AuroraConfig):
        super().__init__(config)
        self.config = config

        self.patch_embedding = AuroraPatchEmbedding(config)

        self.TextEncoder = TextEncoder(config)
        self.VisionEncoder = VisionEncoder(config)
        self.ModalityConnector = ModalityConnector(config)

        self.enc_layers = nn.ModuleList([AuroraDecoderLayer(config, is_causal=False) for _ in range(config.num_enc_layers)])
        self.dec_layers = nn.ModuleList([AuroraDecoderLayer(config, is_causal=True) for _ in range(config.num_dec_layers)])

        self.fuse = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.SiLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, config.hidden_size),
        )

        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.FloatTensor = None,
        text_input_ids: torch.FloatTensor = None,
        text_attention_mask: torch.FloatTensor = None,
        text_token_type_ids: torch.FloatTensor = None,
        vision_ids: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        predict_token_num: Optional[int] = 1,
        inference_token_len: Optional[int] = 48,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        if inputs_embeds is not None:
            x_enc = inputs_embeds
            x_mask = None
        else:
            x_enc, x_mask = self.patch_embedding(input_ids, inference_token_len=inference_token_len)

        x_rec = x_enc

        if x_mask is not None:
            x_mask = rearrange(x_mask, '(s b) n p -> b (s n) p', s=len(self.patch_embedding.threshold_ratio))
            x_mask = x_mask.mean(dim=-1)

        # ===== Encode modalities =====
        if text_input_ids is not None:
            text_features = self.TextEncoder({
                "input_ids": text_input_ids,
                "attention_mask": text_attention_mask,
                "token_type_ids": text_token_type_ids
            })
        else:
            text_features = None

        # If vision_ids is provided (real images), use them; else use pseudo
        if vision_ids is not None:
            vision_features = self.VisionEncoder(vision_ids, type="real")
        else:
            vision_features = self.VisionEncoder(input_ids, type="pseudo")

        # ===== Encoder layers =====
        for encoder_layer in self.enc_layers:
            if output_hidden_states:
                all_hidden_states += (x_enc,)

            layer_outputs = encoder_layer(
                x_enc,
                encoder_hidden_states=None,
                attention_mask=None,
                output_attentions=output_attentions
            )

            x_enc = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states += (x_enc,)

        decay_weights = 0.5 ** torch.arange(predict_token_num)
        decay_weights = decay_weights.unsqueeze(0).unsqueeze(-1).to(x_enc.device)

        from_text, from_vision = self.ModalityConnector(x_enc, text_features, vision_features)
        # ===== export multimodal embeddings =====
        if not self.training and os.getenv("AURORA_DISABLE_EMBED_EXPORT", "0") != "1":
            import uuid
            import numpy as np

            save_dir = os.getenv(
                "AURORA_EMBED_EXPORT_DIR",
                os.path.join(os.getcwd(), "FOR_PAPER", "multimodal_embeddings", "batches"),
            )
            os.makedirs(save_dir, exist_ok=True)

            batch_id = uuid.uuid4().hex[:12]

            time_feat = x_enc[:, -1, :].detach().cpu().numpy()
            vision_feat = from_vision[:, -1, :].detach().cpu().numpy()

            np.save(os.path.join(save_dir, f"time_feat_{batch_id}.npy"), time_feat)
            np.save(os.path.join(save_dir, f"vision_feat_{batch_id}.npy"), vision_feat)

            if from_text is not None:
                text_feat = from_text[:, -1, :].detach().cpu().numpy()
                np.save(os.path.join(save_dir, f"text_feat_{batch_id}.npy"), text_feat)
        if from_text is not None:
            x_enc = x_enc + self.fuse(from_vision + from_text)
        else:
            x_enc = x_enc + self.fuse(from_vision)

        last_token = x_enc[:, -1:, :]
        x_dec = decay_weights * last_token.repeat(1, predict_token_num, 1)

        # ===== Decoder layers =====
        for decoder_layer in self.dec_layers:
            if output_hidden_states:
                all_hidden_states += (x_dec,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    x_dec,
                    x_enc,
                    output_attentions=output_attentions,
                )
            else:
                layer_outputs = decoder_layer(
                    x_dec,
                    x_enc,
                    output_attentions=output_attentions
                )

            x_dec = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states += (x_dec,)

        if not return_dict:
            return tuple(
                v for v in [x_dec, all_hidden_states, all_self_attns] if v is not None
            )

        output_states = (x_rec, x_dec, from_text, from_vision)

        return MoeModelOutputWithPast(
            last_hidden_state=output_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class AuroraPredictHead(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.SiLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.intermediate_size, config.token_len),
        )

    def forward(self, x):
        return self.proj(x)


class AuroraPreTrainedModel(PreTrainedModel):
    config_class = AuroraConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["AuroraDecoderLayer"]

    def _init_weights(self, module):
        pass


class AuroraForPrediction(AuroraPreTrainedModel, TSGenerationMixin):
    def __init__(self, config: AuroraConfig):
        super().__init__(config)

        # --- transformers compatibility (newer versions expect these) ---
        # transformers>=4.4x expects all_tied_weights_keys to be dict-like (has .keys())
        if not hasattr(self, "all_tied_weights_keys") or self.all_tied_weights_keys is None:
            self.all_tied_weights_keys = {}   # MUST be dict, not set
        # some versions use _tied_weights_keys
        if not hasattr(self, "_tied_weights_keys") or self._tied_weights_keys is None:
            self._tied_weights_keys = []
        # --- end compatibility ---

        self.config = config
        self.model = AuroraModel(config)
        self.point_loss = torch.nn.MSELoss(reduction='none')
        self.flow_match = FlowLoss(
            config.token_len, config.hidden_size, config.flow_loss_depth,
            config.hidden_size, config.num_sampling_steps
        )
        self.linear_head = AuroraPredictHead(config)
        self.retriever = PrototypeRetriever(config)

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids: torch.FloatTensor = None,
        text_input_ids: torch.FloatTensor = None,
        text_attention_mask: torch.FloatTensor = None,
        text_token_type_ids: torch.FloatTensor = None,
        vision_ids: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
        robust_weight: Optional[torch.FloatTensor] = None,
        prediction_head: str = "flow",
        loss_masks: Optional[torch.FloatTensor] = None,
        mask_y: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        max_output_length: Optional[int] = None,
        revin: Optional[bool] = True,
        num_samples: Optional[int] = 1,
        inference_token_len: Optional[int] = 48,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # ===== debug NaN/Inf (set env AURORA_DEBUG_NAN=1) =====
        _debug_nan = os.getenv("AURORA_DEBUG_NAN", "0") == "1"

        def _chk(_name: str, _t):
            if not _debug_nan:
                return
            if _t is None:
                return
            if torch.is_tensor(_t):
                if not torch.isfinite(_t).all():
                    finite = _t[torch.isfinite(_t)]
                    fmin = float(finite.min().item()) if finite.numel() else float('nan')
                    fmax = float(finite.max().item()) if finite.numel() else float('nan')
                    bad = int((~torch.isfinite(_t)).sum().item())
                    raise RuntimeError(
                        f"[AURORA_DEBUG_NAN] {_name}: non-finite={bad}, shape={tuple(_t.shape)}, "
                        f"finite_min={fmin}, finite_max={fmax}"
                    )

        if labels is not None:
            if max_output_length is None:
                max_output_length = labels.shape[1]
            predict_token_num = math.ceil(max_output_length / self.config.token_len)
        else:
            predict_token_num = math.ceil(max_output_length / inference_token_len)

        _chk("input_ids_in", input_ids)

        if revin:
            means = input_ids.mean(1, keepdim=True).detach()
            stdev = input_ids.std(dim=1, keepdim=True, unbiased=False).detach() + 1e-5
            input_ids = (input_ids - means) / stdev

        _chk("input_ids_after_revin", input_ids)

        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            text_input_ids=text_input_ids,
            text_attention_mask=text_attention_mask,
            text_token_type_ids=text_token_type_ids,
            vision_ids=vision_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            predict_token_num=predict_token_num,
            inference_token_len=inference_token_len
        )

        hidden_states = outputs[0] if not return_dict else outputs.last_hidden_state
        x_rec, x_dec, from_text, from_vision = hidden_states

        _chk("x_rec", x_rec)
        _chk("x_dec", x_dec)
        _chk("from_vision", from_vision)
        if from_text is not None:
            _chk("from_text", from_text)

        if from_text is not None:
            generated_prototypes = self.retriever(from_text + from_vision, predict_token_num)
        else:
            generated_prototypes = self.retriever(from_vision, predict_token_num)

        _chk("generated_prototypes", generated_prototypes)

        loss = None
        predictions = None
        # eps used for robust filtering and NaN clamping; configurable by env
        eps = float(os.getenv("AURORA_EPS", "1000000.0"))
        mask = None
        if labels is not None:
            _chk("labels_in", labels)
            if revin:
                origin_labels = labels
                labels = (labels - means) / stdev
            _chk("labels_after_revin", labels)

            origin_length = labels.shape[-1]
            target_length = predict_token_num * self.config.token_len
            if origin_length < target_length:
                pad_length = target_length - origin_length
                labels = F.pad(labels, (0, pad_length))
                # mask shape [1, target_length]
                mask = torch.tensor([1] * origin_length + [0] * pad_length, device=labels.device).unsqueeze(0)

            reco = rearrange(self.linear_head(x_rec), 'b n p -> b (n p)')
            fore = rearrange(self.linear_head(x_dec), 'b n p -> b (n p)')
            if revin:
                fore = fore * stdev + means

            _chk("reco", reco)
            _chk("fore", fore)

            # ===== SAFE point loss: avoid empty-mean NaN =====
            reco_loss_all = self.point_loss(reco[:, :input_ids.shape[-1]], input_ids)
            fore_loss_all = self.point_loss(fore[:, :origin_length], origin_labels)
            _chk("reco_loss_all", reco_loss_all)
            _chk("fore_loss_all", fore_loss_all)

            def _safe_filtered_mean(x: torch.Tensor, thr: float) -> torch.Tensor:
                x = torch.nan_to_num(x, nan=0.0, posinf=thr, neginf=thr)
                m = x < thr
                return x[m].mean() if m.any() else x.mean()

            if robust_weight is None:
                point_loss = _safe_filtered_mean(reco_loss_all, eps) + _safe_filtered_mean(fore_loss_all, eps)
            else:
                if float(os.getenv("AURORA_FLOW_LOSS_WEIGHT", "1.0")) != 0.0:
                    raise ValueError("Weighted point-loss ablation requires AURORA_FLOW_LOSS_WEIGHT=0")
                point_loss = sample_weighted_point_loss(reco_loss_all, fore_loss_all, robust_weight, eps)
            point_loss = torch.nan_to_num(point_loss, nan=0.0, posinf=eps, neginf=eps)
            _chk("point_loss", point_loss)

            # ===== Flow matching loss (can be disabled by env) =====
            flow_weight = float(os.getenv("AURORA_FLOW_LOSS_WEIGHT", "1.0"))
            if flow_weight != 0.0:
                shift_labels = labels.unfold(dimension=-1, size=self.config.token_len, step=self.config.token_len)
                bsz, L, _ = shift_labels.shape

                shift_labels = shift_labels.reshape(bsz * L, -1).repeat(self.config.diffusion_batch_mul, 1)
                x_dec_flat = x_dec.reshape(bsz * L, -1).repeat(self.config.diffusion_batch_mul, 1)
                protos = generated_prototypes.reshape(bsz * L, -1).repeat(self.config.diffusion_batch_mul, 1)

                _chk("shift_labels", shift_labels)
                _chk("x_dec_flat", x_dec_flat)
                _chk("protos", protos)
                if mask is not None:
                    _chk("mask", mask)

                flow_loss = self.flow_match(
                    target=shift_labels,
                    z=x_dec_flat.detach(),
                    prototype=protos,
                    eps=eps,
                    mask=mask,
                )
                flow_loss = torch.nan_to_num(flow_loss, nan=0.0, posinf=eps, neginf=eps)
            else:
                flow_loss = point_loss.new_tensor(0.0)

            _chk("flow_loss", flow_loss)

            loss = point_loss + flow_weight * flow_loss
            loss = torch.nan_to_num(loss, nan=0.0, posinf=eps, neginf=eps)
            _chk("loss", loss)

        elif prediction_head == "linear":
            predictions = rearrange(self.linear_head(x_dec), "b n p -> b (n p)")[:, :max_output_length]
            if revin:
                predictions = predictions * stdev + means
            predictions = predictions.unsqueeze(1)
        else:
            predictions = self.flow_match.sample(
                z=rearrange(x_dec, 'b n d -> (b n) d'),
                prototype=rearrange(generated_prototypes, 'b n p -> (b n) p'),
                num_samples=num_samples,
                inference_token_len=inference_token_len
            )
            predictions = rearrange(predictions, '(b n) s p -> b s (n p)', n=predict_token_num)[:, :, :max_output_length]

            if revin:
                stdev = stdev.unsqueeze(1).repeat(1, num_samples, 1)
                means = means.unsqueeze(1).repeat(1, num_samples, 1)
                predictions = (predictions * stdev) + means

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=predictions,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
