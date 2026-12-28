"""Feed-forward transformer with a pitch-driven source-filter head.

tiny-voca-nl의 src/tiny_voca/model.py(Apache-2.0)에서 옮겼다. 고친 것: float64 없이 GPU에서 도는 pulse_train_f32,
GPU를 멈추지 않는 istft와 길이 검사, 한국어 토큰, 실험용 여기 신호 설정과 pitch_jitter 삭제.

All weights start random. Tensor conventions: hidden [B,T,C], frame features
[B,T], waveform [B,S]. Acoustic frame i is centred on sample ``i * hop``.

    phoneme + stress + voice -> transformer encoder -> duration predictor
        -> repeat tokens by duration (supervised durations while training)
        -> frame transformer A -> pitch / voicing / energy
        -> frame transformer B -> filter parameters
        -> harmonic pulse train (from pitch) and noise, each shaped by its
           time-varying filter in the STFT domain -> 24 kHz waveform

The waveform head has no neural upsampling network. The oscillator supplies the
periodicity that a tiny decoder cannot render reliably on its own; the network
only has to predict slowly varying spectral envelopes (complex cepstra), which
is what keeps the voice from sounding buzzy or unstable at this size.
"""

import math
import os
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .text import DEVOICING_IDS, HIGH_VOWEL_IDS, PHONE_IDS, VOWEL_IDS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) positions: no absolute position
    table, so utterances longer than those seen in training stay in range."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        # Mask before the convolution so padded positions cannot leak back in.
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None, method=None):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz.

    Frame values sit at samples i*hop and are interpolated in the log domain.
    ``phase`` [B] is the starting phase in radians.

    ``method``는 "f64"(원본 방식) 또는 "f32"(GPU에서 그대로 계산)다. 주지 않으면 환경 변수 TINY_KO_PULSE를 따르고,
    그것도 없으면 MPS에서만 "f32"를 쓴다. MPS에는 float64가 없어서 "f64"를 고르면 CPU에 다녀온다.
    """
    method = method or os.environ.get("TINY_KO_PULSE") or ("f32" if f0.device.type == "mps" else "f64")
    if method == "f32":
        return pulse_train_f32(f0, sample_rate, hop, limit, phase)
    if method != "f64":
        raise ValueError(f"unknown pulse method {method!r}; expected 'f32' or 'f64'")
    if f0.device.type == "mps":
        return pulse_train_f64(f0.cpu(), sample_rate, hop, limit, None if phase is None else phase.cpu()).to(f0.device)
    return pulse_train_f64(f0, sample_rate, hop, limit, phase)


def _pulses(theta, frequency, sample_rate, limit, tiny):
    """The sum of all harmonics below ``limit * sample_rate`` has the closed form
    sin((K+1/2)x) / (2 sin(x/2)) - 1/2; the top harmonic fades in and out so the
    signal stays continuous while the pitch glides."""
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    peak = denominator.abs() < tiny
    core = torch.where(peak, whole, torch.sin((whole + 0.5) * theta) / torch.where(peak, torch.ones_like(denominator), denominator) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return wave * torch.sqrt(2.0 / harmonics)


def pulse_train_f64(f0, sample_rate, hop, limit=0.47, phase=None):
    """원본 방식. 위상을 float64로 처음부터 끝까지 더한다."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    return _pulses(torch.remainder(theta, 2 * math.pi), frequency, sample_rate, limit, 1e-7).float()


def _log1p(x):
    """Metal의 log1p는 작은 값에서 float32만큼 정확하지 않다. 작은 값은 급수로 구한다."""
    z = x / (2 + x)
    q = z * z
    return torch.where(x.abs() < 0.1, 2 * z * (1 + q * (1 / 3 + q * (1 / 5 + q / 7))), torch.log(1 + x))


def _expm1(x):
    return torch.where(x.abs() < 0.1, x * (1 + x / 2 * (1 + x / 3 * (1 + x / 4 * (1 + x / 5)))), torch.exp(x) - 1)


def pulse_train_f32(f0, sample_rate, hop, limit=0.47, phase=None):
    """``pulse_train_f64`` with float32 and int32 only (Metal, ONNX, the web).

    가장 높은 배음은 위상 오차를 수백 배로 키운다. 그래서 주파수의 상대 오차가 1e-7만 돼도 30초 뒤에는 고음의 위상이
    틀어진다. 프레임이 나아간 위상을 셋으로 나눠 이것을 막는다.

    - f0의 정수 Hz 부분은 1/sample_rate 주기를 단위로 하는 정수라서 오차 없이 더한다.
    - 1 Hz 미만 부분과 프레임 안에서 음높이가 미끄러지는 부분은 작아서 float32로 구한 뒤 2^-28 주기 단위의 정수로 바꾼다.
      14비트씩 두 자리로 나눠 더하므로 int32가 넘치지 않는다(65,000프레임까지).
    - 프레임 안의 위상은 몇 주기뿐이라 float32로 충분하다.
    """
    f0 = f0.float().clamp_min(1.0)
    following = torch.cat((f0[:, 1:], f0[:, -1:]), dim=1)
    ramp = torch.arange(hop, device=f0.device, dtype=torch.float32) / hop
    growth = _expm1(_log1p((following - f0) / f0)[..., None] * ramp)
    ratio = 1 + growth
    excess = torch.cumsum(growth, dim=2)         # exactly 0 for a steady pitch
    step = f0 / sample_rate
    # Cycles completed before each frame, modulo one.
    hertz = torch.floor(f0)
    exact = (hertz.int() * hop) % sample_rate
    rest = (f0 - hertz) * (hop / sample_rate) + step * excess[..., -1]
    scaled = (rest - torch.floor(rest)) * 2 ** 14
    high = torch.floor(scaled)
    low = torch.round((scaled - high) * 2 ** 14)

    def before(value):
        return torch.cumsum(value, dim=1, dtype=torch.int32) - value
    start = ((before(exact) % sample_rate).float() / sample_rate + (before(high.int()) % 2 ** 14).float() / 2 ** 14
             + before(low.int()).float() / 2 ** 28)
    if phase is not None:
        start = start + phase.float()[:, None] / (2 * math.pi)
    cycles = start[..., None] + step[..., None] * (torch.arange(1, hop + 1, device=f0.device, dtype=torch.float32) + excess)
    # Centred on the pulse, where the closed form divides two small numbers and
    # float32 is most precise near zero.
    theta = 2 * math.pi * (cycles - torch.round(cycles))
    return _pulses(theta.flatten(1), (f0[..., None] * ratio).flatten(1), sample_rate, limit, 1e-6)


def overlap_add(frames, hop):
    """Windowed frames [B, T, fft] -> [B, (T - 1) * hop + fft]."""
    overlap = frames.shape[-1] // hop
    parts = frames.unflatten(-1, (overlap, hop))
    return sum(F.pad(parts[:, :, i], (0, 0, i, overlap - 1 - i)) for i in range(overlap)).flatten(1)


def filtered(source, response, fft, hop, window):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT.

    torch.istft는 창의 합이 0인지 값을 읽어 검사해서 부를 때마다 GPU를 기다린다. 창과 간격은 Config가 이미 검사하므로
    같은 계산을 직접 한다.
    """
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True).transpose(1, 2)
    if spectrum.shape[1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    wave = overlap_add(torch.fft.irfft(spectrum * response, n=fft, dim=-1) * window, hop)
    envelope = overlap_add(window.square().expand(1, spectrum.shape[1], fft), hop)
    kept = slice(fft // 2, fft // 2 + source.shape[-1])
    return wave[:, kept] / envelope[:, kept]


def cepstrum_response(causal, anticausal, fft):
    """Complex frequency response exp(FFT(cepstrum)). Causal coefficients give a
    minimum-phase filter; anticausal ones add a maximum-phase part (glottal pulse)."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    """Harmonic-plus-noise synthesis controlled per frame by two linear heads."""

    # Candidate source-noise power fractions used to fit the three-band calibration.
    excitation_grid = (0., .02, .08, .20, .40, .65, .90)

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        if c.calibrated_excitation:
            self.excitation_cost = nn.Linear(c.channels, 3 * len(self.excitation_grid))
            self.register_buffer("fractions", torch.tensor(self.excitation_grid), persistent=False)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):   # start quiet and spectrally flat
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0      # coefficient 0 is the log gain and needs range
            return scale
        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        """Sub-frame j uses frame j // steps; indices past an utterance's end
        repeat its last sub-frame so padding never changes real audio. Two extra
        sub-frames cover the half window of zeros appended to the source."""
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        # Half a window of trailing zeros: the frames around an utterance's end are
        # then the same whether it stands alone or is padded inside a batch.
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def excitation_fractions(self, hidden):
        costs = self.excitation_cost(hidden).reshape(*hidden.shape[:-1], 3, len(self.excitation_grid))
        # Smooth the minimum of the estimated reference errors. Adjacent candidates
        # often have indistinguishable costs, especially on strongly voiced frames.
        return (torch.softmax(-costs / .025, dim=-1) * self.fractions).sum(-1)

    def excitation_basis(self, device=None):
        """Smooth crossover shared by the desktop and ONNX renderers."""
        c = self.config
        hz = torch.arange(c.synth_fft // 2 + 1, device=device) * (c.sample_rate / c.synth_fft)
        rises = [((hz - low) / (high - low)).clamp(0, 1)
                 for low, high in ((500, 1000), (1800, 2200), (3600, 4400))]
        return torch.stack((rises[0] - rises[1], rises[1] - rises[2], rises[2]))

    def _harmonic_wave(self, pulses, response, noise, lengths, here, following, fractions):
        """Replace part of the pitched source with noise under its learned filter.
        Training omits ``fractions`` and uses the plain pulse excitation."""
        c = self.config
        shape_args = (c.synth_fft, c.synth_hop, self.synth_window)
        if fractions is None:
            return self._shape(pulses, response, *shape_args)
        bands = (self._take(fractions, here) + self._take(fractions, following)) / 2
        share = (bands @ self.excitation_basis(noise.device)).clamp(0, 1)
        # Reverse each real row, so the second source is deterministic under padding.
        sample = torch.arange(noise.shape[1], device=noise.device)[None]
        end = lengths[:, None] * c.hop
        breath = noise.gather(1, (end - 1 - sample).clamp_min(0)) * (sample < end)
        return (self._shape(pulses, response * (1 - share).sqrt(), *shape_args)
                + self._shape(breath, response * share.sqrt(), *shape_args))

    def forward(self, hidden, f0, lengths, noise=None, phase=None, fractions=None):
        """``fractions`` [B, T, 3]: noise power share per band (``excitation_basis``)."""
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            # Harmonic branch: envelope interpolated between frames, one gain per sub-frame.
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = 0.5 * (self._take(h[..., :c.cep_causal], here) + self._take(h[..., :c.cep_causal], following)) * self.causal_lifter
            anti = 0.5 * (self._take(h[..., c.cep_causal:split], here) + self._take(h[..., c.cep_causal:split], following)) * self.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            # Noise branch: one envelope per frame, four gains per frame for sharp consonants.
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep], sub // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            # Hold the last real pitch value through padding: the pitch glide inside an
            # utterance's final frame must not depend on what the batch was padded with.
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            noise = noise * audible
            wave = (self._harmonic_wave(pulses, harmonic_response, noise, lengths, here, following, fractions)
                    + self._shape(noise, noise_response, c.noise_fft, c.noise_hop, self.noise_window))
            return wave * audible


class TinyVoca(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(3, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        # Outputs per token: log(1 + frames) and, for pause-capable tokens, a
        # "has frames at all" logit. A pause is absent more often than present, so
        # one regression would average both cases into a pause that is too short.
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Outputs: continuous log(F0/reference), voiced logit, normalized log RMS energy.
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)
        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        # 목소리마다 말 길이에 곱하는 값. 학습은 쓰지 않고 calibrate.py가 정한다.
        self.register_buffer("duration_scale", torch.ones(len(c.speakers)), persistent=False)
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[sorted(VOWEL_IDS)] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)
        for name, ids in (("high_vowel_tokens", HIGH_VOWEL_IDS), ("devoicing_tokens", DEVOICING_IDS)):
            flags = torch.zeros(c.vocab_size, dtype=torch.bool)
            flags[sorted(ids)] = True
            self.register_buffer(name, flags, persistent=False)

    def must_voice(self, tokens):
        """``text.must_voice`` for a batch: vowels that are always voiced."""
        previous = torch.cat((torch.zeros_like(tokens[:, :1]), tokens[:, :-1]), dim=1)
        return self.vowel_tokens[tokens] & ~(self.high_vowel_tokens[tokens] & self.devoicing_tokens[previous])

    def encode(self, tokens, stress, lengths, speakers, check=True):
        """``check=False`` skips the value checks, which make a GPU wait. Training
        batches were already checked by ``AnnotatedDataset`` and ``collate``."""
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], speakers[B]")
        if check and (tokens.shape[1] > self.config.max_tokens or bool(((lengths < 1) | (lengths > tokens.shape[1])).any())):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(speakers)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(self, hidden, durations, token_mask, speakers, size=None):
        """Repeat token states by integer durations (zero is allowed for pause
        tokens) and add each frame's position inside its token. ``size`` is the
        padded frame count of a batch checked by ``collate``; without it the
        durations are checked here, which makes a GPU wait."""
        lengths = durations.sum(1)
        if size is None:
            if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
                raise ValueError("invalid durations")
            if bool((lengths < 1).any()):
                raise ValueError("utterance has no frames")
            size = int(lengths.max())
            if size > self.config.max_frames:
                raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_voices(speakers)[:, None]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        """What the decoder is conditioned on when it is not teacher-forced."""
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden, mask, tokens, speed=1.0):
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        # Every phoneme is audible for at least one frame. A pause-capable token
        # (edge, punctuation, word boundary) lasts its predicted length when the
        # presence logit says there is a pause, and vanishes otherwise.
        present = self.phone_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        """Scale the predicted pitch movement around each utterance's voiced mean.
        Regression predicts a flatter contour than the recordings; values above 1
        restore range (1.0 leaves the prediction untouched)."""
        if pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, voiced_vowels=True):
        """Free-running synthesis: predicted durations, pitch, voicing and energy."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        hidden, mask = self.encode(tokens, stress, lengths, speakers)
        durations = self.predict_durations(hidden, mask, tokens, speed / self.duration_scale[speakers][:, None])
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if voiced_vowels:
            # The pitch tracker missed creaky vowels in the recordings, and the
            # voicing predictor learned to drop whole vowels (heard as a whispered
            # word). A vowel is voiced by definition, so its frames are kept voiced.
            ends = durations.cumsum(1)
            frame = torch.arange(frames.shape[1], device=tokens.device)[None].expand(len(lengths), -1).contiguous()
            owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
            vowel = self.must_voice(tokens).gather(1, owner) & frame_mask
            prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                                 prosody[..., 2:]), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        # One noise stream per row, drawn at the row's own length, so batching or
        # padding never changes a row's audio.
        noise = nn.utils.rnn.pad_sequence([torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + row))
                                           for row, n in enumerate(frame_lengths)], batch_first=True).to(hidden.device)
        fractions = self.vocoder.excitation_fractions(acoustic.float()) if self.config.calibrated_excitation else None
        wave = self.vocoder(acoustic, self.frequency(prosody[..., 0] + pitch_shift), frame_lengths, noise=noise, fractions=fractions)
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask}
