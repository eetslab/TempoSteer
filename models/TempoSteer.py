import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Tokenizer

GPT2_MODEL_ID = "openai-community/gpt2"


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class TemporalLexicalDirectionAdapter(nn.Module):
    def __init__(
        self,
        d_model,
        lexical_directions,
        hidden_dim=32,
        gamma_init=0.1,
        eps=1e-6
    ):
        super(TemporalLexicalDirectionAdapter, self).__init__()

        self.d_model = d_model
        self.num_directions = lexical_directions.size(0)
        self.eps = eps

        self.register_buffer(
            "lexical_directions",
            F.normalize(lexical_directions, dim=-1)
        )

        self.stat_mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_directions)
        )

        self.gamma = nn.Parameter(torch.tensor(gamma_init))

        nn.init.normal_(self.stat_mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.stat_mlp[-1].bias)

    def _extract_stats(self, x):
        slope = x[:, -1:] - x[:, :1]

        std = torch.std(x, dim=-1, keepdim=True, unbiased=False)

        x_left = x[:, :-1]
        x_right = x[:, 1:]

        x_left = x_left - x_left.mean(dim=-1, keepdim=True)
        x_right = x_right - x_right.mean(dim=-1, keepdim=True)

        autocorr = (x_left * x_right).mean(dim=-1, keepdim=True)
        autocorr = autocorr / (
            torch.sqrt((x_left ** 2).mean(dim=-1, keepdim=True) + self.eps) *
            torch.sqrt((x_right ** 2).mean(dim=-1, keepdim=True) + self.eps)
        )

        freq = torch.fft.rfft(x, dim=-1)
        power = torch.abs(freq) ** 2

        high_start = power.size(-1) // 2
        high_power = power[:, high_start:].sum(dim=-1, keepdim=True)
        total_power = power.sum(dim=-1, keepdim=True) + self.eps

        high_freq_ratio = high_power / total_power

        value_range = x.max(dim=-1, keepdim=True).values - x.min(dim=-1, keepdim=True).values

        stats = torch.cat(
            [
                slope,
                std,
                autocorr,
                high_freq_ratio,
                value_range
            ],
            dim=-1
        )

        stats = torch.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0)

        return stats

    def forward(self, z, x):
        stats = self._extract_stats(x)

        alpha = torch.tanh(self.stat_mlp(stats.to(z.dtype)))

        lexical_bias = torch.matmul(
            alpha,
            self.lexical_directions.to(z.dtype)
        )

        z = z + self.gamma.to(z.dtype) * lexical_bias.unsqueeze(1)

        return z


class UniPatchTLDAdapter(nn.Module):
    def __init__(self, configs):
        super(UniPatchTLDAdapter, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.d_model = configs.d_model

        self.period_len = configs.period_len
        self.seg_num_x = (self.seq_len + self.period_len - 1) // self.period_len
        self.seg_num_y = (self.pred_len + self.period_len - 1) // self.period_len

        self.decomp_kernel = configs.decomp_kernel
        self.decomp = series_decomp(self.decomp_kernel)

        self.gpt2 = GPT2Model.from_pretrained(GPT2_MODEL_ID, use_safetensors=True)
        self.gpt2.h = self.gpt2.h[:configs.llm_layers]
        self.tokenizer = GPT2Tokenizer.from_pretrained(GPT2_MODEL_ID)

        self.token_num = configs.token_num
        self.token_dim = configs.token_dim

        self.input_pad_len = self.seg_num_x * self.period_len
        self.output_pad_len = self.seg_num_y * self.period_len

        tokenizer_base = torch.zeros(
            self.token_num * self.token_dim,
            self.input_pad_len
        )

        detokenizer_base = torch.zeros(
            self.output_pad_len,
            self.token_num * self.token_dim
        )

        self._init_tokenizer_as_phase(tokenizer_base)
        self._init_detokenizer_as_phase(detokenizer_base)

        self.register_buffer("tokenizer_base", tokenizer_base)
        self.register_buffer("detokenizer_base", detokenizer_base)

        self.tokenizer_delta = nn.Parameter(torch.zeros_like(tokenizer_base))
        self.detokenizer_delta = nn.Parameter(torch.zeros_like(detokenizer_base))

        self.season_embed = nn.Linear(self.token_dim, self.d_model)

        lexical_directions = self._build_lexical_directions()

        self.tld_adapter = TemporalLexicalDirectionAdapter(
            d_model=self.d_model,
            lexical_directions=lexical_directions,
            hidden_dim=getattr(configs, "tld_hidden_dim", 64),
            gamma_init=getattr(configs, "tld_gamma_init", 0.1),
            eps=getattr(configs, "tld_eps", 1e-6)
        )

        self.season_pre_out = nn.Linear(self.d_model, self.token_dim)

        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

    def _word_vector(self, word):
        ids = self.tokenizer.encode(
            " " + word,
            add_special_tokens=False
        )

        ids = torch.tensor(
            ids,
            dtype=torch.long,
            device=self.gpt2.wte.weight.device
        )

        vector = self.gpt2.wte.weight[ids].mean(dim=0)

        return vector

    def _build_lexical_directions(self):
        pairs = [
            ("increase", "decrease"),
            ("rising", "falling"),
            ("stable", "volatile"),
            ("smooth", "noisy"),
            ("periodic", "irregular"),
            ("cyclic", "random"),
            ("peak", "valley"),
            ("high", "low"),
            ("abrupt", "gradual"),
            ("spike", "smooth")
        ]

        directions = []

        with torch.no_grad():
            for pos_word, neg_word in pairs:
                direction = self._word_vector(pos_word) - self._word_vector(neg_word)
                directions.append(direction)

        directions = torch.stack(directions, dim=0)

        return directions

    def _flat_input_index(self, seg_idx, phase_idx):
        return seg_idx * self.period_len + phase_idx

    def _flat_token_index(self, token_idx, dim_idx):
        return token_idx * self.token_dim + dim_idx

    def _flat_output_index(self, seg_idx, phase_idx):
        return seg_idx * self.period_len + phase_idx

    def _init_tokenizer_as_phase(self, weight):
        for n in range(self.seg_num_x):
            for p in range(self.period_len):
                in_idx = self._flat_input_index(n, p)
                out_idx = self._flat_token_index(p, n)
                weight[out_idx, in_idx] = 1.0

    def _init_detokenizer_as_phase(self, weight):
        for sy in range(self.seg_num_y):
            for p in range(self.period_len):
                out_idx = self._flat_output_index(sy, p)
                token_idx = self._flat_token_index(p, sy)
                weight[out_idx, token_idx] = 1.0

    def _normalize(self, x):
        means = x.mean(1, keepdim=True).detach()

        x = x - means

        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()

        x = x / stdev

        return x, means, stdev

    def _renormalize(self, x, means, stdev):
        return x * stdev + means

    def _to_canonical_grid(self, x):
        B, L, C = x.shape
        P = self.period_len

        x = x.permute(0, 2, 1).contiguous()

        target_len = self.seg_num_x * P
        pad_len = target_len - L

        if pad_len > 0:
            x = torch.cat([x[:, :, :pad_len], x], dim=-1)

        x = x.reshape(B * C, target_len)

        return x

    def forward(self, x):
        B, _, C = x.shape

        x, means, stdev = self._normalize(x)

        seasonal, trend = self.decomp(x)

        season_flat = self._to_canonical_grid(seasonal)

        tokenizer_weight = self.tokenizer_base + self.tokenizer_delta
        season_tokens = F.linear(season_flat, tokenizer_weight)

        season_tokens = season_tokens.view(
            B * C,
            self.token_num,
            self.token_dim
        )

        season_tokens = self.season_embed(season_tokens)

        season_tokens = self.tld_adapter(
            season_tokens,
            season_flat
        )

        out_season = self.gpt2(
            inputs_embeds=season_tokens,
            use_cache=False,
        ).last_hidden_state

        out_season = self.season_pre_out(out_season)

        out_flat = out_season.reshape(
            B * C,
            self.token_num * self.token_dim
        )

        detokenizer_weight = self.detokenizer_base + self.detokenizer_delta
        season_pred_flat = F.linear(out_flat, detokenizer_weight)

        season_pred = season_pred_flat.view(
            B,
            C,
            self.output_pad_len
        )

        season_pred = season_pred[:, :, :self.pred_len]
        season_pred = season_pred.permute(0, 2, 1).contiguous()

        trend = trend.permute(0, 2, 1).contiguous()

        trend = self.trend_linear(trend)

        trend_pred = trend.permute(0, 2, 1).contiguous()

        pred = season_pred + trend_pred

        pred = self._renormalize(pred, means, stdev)

        return pred
