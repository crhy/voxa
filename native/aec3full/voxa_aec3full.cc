// WebRTC AEC3 with its configuration reachable from Python (crhy/voxa#72, Hearing 2 "aec3full").
// The pywebrtc-audio wheel bakes AEC3's config in; its suppressor turns a user who talks over
// Voxa down by ~28 dB. This shim builds the SAME AEC3 (the system's webrtc-audio-processing-1,
// BSD-3) through AudioProcessing's public echo-control hook with a config the caller tunes:
// "name=value;name=value" for the double-talk (dominant near-end) and suppressor fields.
// C ABI only, used over ctypes: vx_aec3_create / vx_aec3_process / vx_aec3_destroy.
// Builds against webrtc-audio-processing 1.x (Debian, the bench) and 2.x (-DVX_WAP2: the GNOME 50
// Flatpak runtime), using that version's own source headers for the private AEC3 class.
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "api/audio/echo_canceller3_config.h"
#include "api/audio/echo_control.h"
#include "modules/audio_processing/aec3/echo_canceller3.h"
#ifdef VX_WAP2
#include <optional>
#include "api/audio/audio_processing.h"
#include "api/scoped_refptr.h"
#else
#include "modules/audio_processing/include/audio_processing.h"
#endif

namespace {

class Factory : public webrtc::EchoControlFactory {
 public:
  explicit Factory(const webrtc::EchoCanceller3Config& c) : config_(c) {}
  std::unique_ptr<webrtc::EchoControl> Create(int rate, int render_ch, int capture_ch) override {
#ifdef VX_WAP2
    return std::make_unique<webrtc::EchoCanceller3>(config_, std::nullopt, rate, render_ch, capture_ch);
#else
    return std::make_unique<webrtc::EchoCanceller3>(config_, rate, render_ch, capture_ch);
#endif
  }
 private:
  webrtc::EchoCanceller3Config config_;
};

bool set_field(webrtc::EchoCanceller3Config& c, const std::string& k, float v) {
  auto& s = c.suppressor;
  auto& d = s.dominant_nearend_detection;
#define F(name, field) if (k == name) { field = v; return true; }
#define I(name, field) if (k == name) { field = static_cast<int>(v); return true; }
#define B(name, field) if (k == name) { field = v != 0.f; return true; }
  F("dne.enr_threshold", d.enr_threshold)
  F("dne.enr_exit_threshold", d.enr_exit_threshold)
  F("dne.snr_threshold", d.snr_threshold)
  I("dne.hold_duration", d.hold_duration)
  I("dne.trigger_threshold", d.trigger_threshold)
  B("dne.use_during_initial_phase", d.use_during_initial_phase)
  F("nearend.lf.enr_transparent", s.nearend_tuning.mask_lf.enr_transparent)
  F("nearend.lf.enr_suppress", s.nearend_tuning.mask_lf.enr_suppress)
  F("nearend.lf.emr_transparent", s.nearend_tuning.mask_lf.emr_transparent)
  F("nearend.hf.enr_transparent", s.nearend_tuning.mask_hf.enr_transparent)
  F("nearend.hf.enr_suppress", s.nearend_tuning.mask_hf.enr_suppress)
  F("nearend.hf.emr_transparent", s.nearend_tuning.mask_hf.emr_transparent)
  F("nearend.max_inc_factor", s.nearend_tuning.max_inc_factor)
  F("nearend.max_dec_factor_lf", s.nearend_tuning.max_dec_factor_lf)
  F("normal.lf.enr_transparent", s.normal_tuning.mask_lf.enr_transparent)
  F("normal.lf.enr_suppress", s.normal_tuning.mask_lf.enr_suppress)
  F("normal.hf.enr_transparent", s.normal_tuning.mask_hf.enr_transparent)
  F("normal.hf.enr_suppress", s.normal_tuning.mask_hf.enr_suppress)
  B("subband.use", s.use_subband_nearend_detection)
  F("subband.nearend_threshold", s.subband_nearend_detection.nearend_threshold)
  F("subband.snr_threshold", s.subband_nearend_detection.snr_threshold)
  F("high_bands.max_gain_during_echo", s.high_bands_suppression.max_gain_during_echo)
  F("floor_first_increase", s.floor_first_increase)
  F("ep.default_gain", c.ep_strength.default_gain)
  B("ep.bounded_erl", c.ep_strength.bounded_erl)
#undef F
#undef I
#undef B
  return false;
}

struct State {
#ifdef VX_WAP2
  rtc::scoped_refptr<webrtc::AudioProcessing> apm;
#else
  std::unique_ptr<webrtc::AudioProcessing> apm;
#endif
  int rate;
};

}  // namespace

extern "C" {

// Returns nullptr on a bad rate; unknown config keys are reported through *unknown (count).
void* vx_aec3_create(int rate, const char* config, int* unknown) {
  if (rate != 16000 && rate != 32000 && rate != 48000) return nullptr;
  webrtc::EchoCanceller3Config c;
  int bad = 0;
  std::string spec = config ? config : "";
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t end = spec.find(';', pos);
    if (end == std::string::npos) end = spec.size();
    std::string item = spec.substr(pos, end - pos);
    size_t eq = item.find('=');
    if (eq != std::string::npos && !set_field(c, item.substr(0, eq), std::strtof(item.c_str() + eq + 1, nullptr))) bad++;
    pos = end + 1;
  }
  if (unknown) *unknown = bad;
  auto state = new State;
  state->rate = rate;
#ifdef VX_WAP2
  state->apm = webrtc::AudioProcessingBuilder().SetEchoControlFactory(std::make_unique<Factory>(c)).Create();
#else
  state->apm.reset(webrtc::AudioProcessingBuilder().SetEchoControlFactory(std::make_unique<Factory>(c)).Create());
#endif
  webrtc::AudioProcessing::Config pc;
  pc.echo_canceller.enabled = true;
  pc.echo_canceller.mobile_mode = false;
  pc.high_pass_filter.enabled = true;
  pc.noise_suppression.enabled = false;
  pc.gain_controller1.enabled = false;
  pc.gain_controller2.enabled = false;
  state->apm->ApplyConfig(pc);
  return state;
}

// One 10 ms frame: rate/100 samples of mic and of the reference played at the same time, -1..1.
int vx_aec3_process(void* handle, const float* mic, const float* ref, float* out) {
  auto* s = static_cast<State*>(handle);
  if (!s) return -1;
  webrtc::StreamConfig sc(s->rate, 1);
  const float* r[1] = {ref};
  float rcopy[480];
  float* rdst[1] = {rcopy};
  if (s->apm->ProcessReverseStream(r, sc, sc, rdst) != 0) return -2;
  s->apm->set_stream_delay_ms(0);
  const float* m[1] = {mic};
  float* o[1] = {out};
  return s->apm->ProcessStream(m, sc, sc, o) == 0 ? 0 : -3;
}

void vx_aec3_destroy(void* handle) { delete static_cast<State*>(handle); }

}  // extern "C"
