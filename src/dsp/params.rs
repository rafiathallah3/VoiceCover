use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoiceCategory {
    Clean,
    AiVoices,
    RetroComms,
    Character,
    SciFiFx,
    Custom,
}

impl VoiceCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean & Studio",
            Self::AiVoices => "AI Voices",
            Self::RetroComms => "Retro & Comms",
            Self::Character => "Character (DSP)",
            Self::SciFiFx => "Sci-Fi & FX",
            Self::Custom => "Custom",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Clean => "Studio",
            Self::AiVoices => "AI Voices",
            Self::RetroComms => "Retro",
            Self::Character => "Character",
            Self::SciFiFx => "Sci-Fi",
            Self::Custom => "Custom",
        }
    }

    pub const ALL_FILTERS: [Self; 6] = [
        Self::AiVoices,
        Self::Clean,
        Self::RetroComms,
        Self::Character,
        Self::SciFiFx,
        Self::Custom,
    ];
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DspParams {
    // Pitch & Formant
    pub pitch_semitones: f32,
    pub formant_shift: f32,
    pub sub_octave_mix: f32,

    // Tone & Bandwidth
    pub highpass_hz: f32,
    pub lowpass_hz: f32,
    pub mid_boost_db: f32,
    pub mid_freq_hz: f32,
    pub mid_q: f32,

    // Retro / Comms / Distortion (2014 Lobby Mic, Walkie-Talkie, Megaphone)
    pub drive_db: f32,
    pub hard_clip: f32,
    pub downsample_factor: f32,
    pub bit_depth: f32,
    pub packet_dropout: f32,
    pub radio_static: f32,

    // Modulation & Space
    pub ring_mod_hz: f32,
    pub ring_mod_mix: f32,
    pub comb_delay_ms: f32,
    pub comb_feedback: f32,
    pub reverb_mix: f32,
    pub reverb_room_size: f32,

    // Mix & Output
    pub dry_wet: f32,
    pub output_gain_db: f32,
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            pitch_semitones: 0.0,
            formant_shift: 0.0,
            sub_octave_mix: 0.0,
            highpass_hz: 60.0,
            lowpass_hz: 18_000.0,
            mid_boost_db: 0.0,
            mid_freq_hz: 1_500.0,
            mid_q: 1.0,
            drive_db: 0.0,
            hard_clip: 0.0,
            downsample_factor: 1.0,
            bit_depth: 16.0,
            packet_dropout: 0.0,
            radio_static: 0.0,
            ring_mod_hz: 0.0,
            ring_mod_mix: 0.0,
            comb_delay_ms: 0.0,
            comb_feedback: 0.0,
            reverb_mix: 0.0,
            reverb_room_size: 0.5,
            dry_wet: 1.0,
            output_gain_db: 0.0,
        }
    }
}

impl DspParams {
    /// Clamps every parameter to a numerically safe audio-thread range so
    /// edited JSON configs or slider drags can never destabilize biquads or FFTs.
    pub fn sanitized(&self) -> Self {
        let safe = |v: f32, min: f32, max: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(min, max)
            } else {
                fallback
            }
        };

        let hp = safe(self.highpass_hz, 20.0, 2_000.0, 60.0);
        let lp = safe(self.lowpass_hz, (hp + 200.0).min(18_000.0), 20_000.0, 18_000.0);

        Self {
            pitch_semitones: safe(self.pitch_semitones, -12.0, 12.0, 0.0),
            formant_shift: safe(self.formant_shift, -0.40, 0.40, 0.0),
            sub_octave_mix: safe(self.sub_octave_mix, 0.0, 1.0, 0.0),
            highpass_hz: hp,
            lowpass_hz: lp,
            mid_boost_db: safe(self.mid_boost_db, -12.0, 18.0, 0.0),
            mid_freq_hz: safe(self.mid_freq_hz, 250.0, 5_000.0, 1_500.0),
            mid_q: safe(self.mid_q, 0.4, 8.0, 1.0),
            drive_db: safe(self.drive_db, 0.0, 36.0, 0.0),
            hard_clip: safe(self.hard_clip, 0.0, 1.0, 0.0),
            downsample_factor: safe(self.downsample_factor, 1.0, 12.0, 1.0),
            bit_depth: safe(self.bit_depth, 4.0, 16.0, 16.0),
            packet_dropout: safe(self.packet_dropout, 0.0, 1.0, 0.0),
            radio_static: safe(self.radio_static, 0.0, 0.25, 0.0),
            ring_mod_hz: safe(self.ring_mod_hz, 0.0, 450.0, 0.0),
            ring_mod_mix: safe(self.ring_mod_mix, 0.0, 1.0, 0.0),
            comb_delay_ms: safe(self.comb_delay_ms, 0.0, 25.0, 0.0),
            comb_feedback: safe(self.comb_feedback, 0.0, 0.85, 0.0),
            reverb_mix: safe(self.reverb_mix, 0.0, 0.80, 0.0),
            reverb_room_size: safe(self.reverb_room_size, 0.1, 0.95, 0.5),
            dry_wet: safe(self.dry_wet, 0.0, 1.0, 1.0),
            output_gain_db: safe(self.output_gain_db, -12.0, 12.0, 0.0),
        }
    }

    pub fn needs_pitch_formant(&self) -> bool {
        self.pitch_semitones.abs() > 0.04
            || self.formant_shift.abs() > 0.01
            || self.sub_octave_mix > 0.01
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoicePreset {
    pub id: String,
    pub name: String,
    pub tagline: String,
    pub category: VoiceCategory,
    pub icon: String,
    #[serde(default)]
    pub is_custom: bool,
    /// When `Some(model_id)`, selecting this preset routes audio through the
    /// native Rust ONNX RVC v2 neural voice engine instead of pure DSP.
    #[serde(default)]
    pub ai_model_id: Option<String>,
    pub params: DspParams,
}
