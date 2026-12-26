//! Sound: a device plays what a function hands over, in as many channels as the device has.

use super::{P, Sdl, text};
use std::ffi::{c_int, c_void};

const AUDIO: u32 = 0x10;
const FLOAT: u32 = if cfg!(target_endian = "little") { 0x8120 } else { 0x9120 };
/// Whatever the system plays on, followed when the player picks another one there.
const DEFAULT: u32 = 0xFFFF_FFFF;

/// SDL_AudioSpec.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RawSpec {
    format: u32,
    channels: c_int,
    rate: c_int,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: u32,
    pub name: String,
}

/// Fills so many samples, the channels of one moment after another: left, right; 5.1: left, right, centre, deep, side left, side right; 7.1: left, right, centre, deep,
/// back left, back right, side left, side right. The second number: how many channels there are.
pub type Fill = dyn FnMut(&mut [f32], usize) + Send;

struct Player {
    sdl: &'static Sdl,
    fill: Box<Fill>,
    channels: usize,
    buffer: Vec<f32>,
}

/// A device that plays, until this is dropped.
pub struct Output {
    sdl: &'static Sdl,
    stream: P,
    _player: Box<Player>,
    pub channels: usize,
    /// What the device itself has: channels, samples a second, samples asked for at once.
    pub device: (usize, u32, u32),
    pub name: String,
}
unsafe impl Send for Output {}

unsafe extern "C" fn more(user: *mut c_void, stream: P, want: c_int, _: c_int) {
    // SAFETY: the player this stream was opened with; only this calls it, one call at a time.
    let p = unsafe { &mut *(user as *mut Player) };
    let frame = p.channels * 4;
    let n = (want.max(0) as usize).div_ceil(frame) * p.channels;
    if n == 0 {
        return;
    }
    p.buffer.resize(n, 0.0);
    (p.fill)(&mut p.buffer, p.channels);
    // SAFETY: the samples just made; SDL copies them.
    unsafe { (p.sdl.api.PutAudioStreamData)(stream, p.buffer.as_ptr() as _, (n * 4) as c_int) };
}

impl Sdl {
    fn sound(&self) -> Result<(), String> {
        self.hint("SDL_AUDIO_DEVICE_STREAM_ROLE", "Game");
        self.start(AUDIO)
    }
    /// The devices that can play.
    pub fn sound_devices(&self) -> Vec<Device> {
        if self.sound().is_err() {
            return Vec::new();
        }
        let mut n = 0;
        // SAFETY: a list of SDL's, freed.
        unsafe {
            let l = (self.api.GetAudioPlaybackDevices)(&mut n);
            self.list(l, n).into_iter().map(|id| Device { id, name: text((self.api.GetAudioDeviceName)(id)) }).collect()
        }
    }
    /// Plays on a device (None: the system's own choice, also when that changes) what `fill` hands over, `rate` samples a second, `together` of them at a time
    /// (a hint: the device has the last word). `channels`: 2, 6 or 8; None: as many of these as the device has.
    pub fn play(&'static self, device: Option<u32>, channels: Option<usize>, rate: u32, together: u32, fill: Box<Fill>) -> Result<Output, String> {
        self.sound()?;
        self.hint("SDL_AUDIO_DEVICE_SAMPLE_FRAMES", &together.to_string());
        let id = device.unwrap_or(DEFAULT);
        let (mut has, mut at_once) = (RawSpec::default(), 0);
        // SAFETY: numbers to fill in.
        if !unsafe { (self.api.GetAudioDeviceFormat)(id, &mut has, &mut at_once) } {
            return Err(self.error());
        }
        let channels = channels.unwrap_or(match has.channels {
            8.. => 8,
            6..=7 => 6,
            _ => 2,
        });
        let mut player = Box::new(Player { sdl: self, fill, channels, buffer: Vec::new() });
        let spec = RawSpec { format: FLOAT, channels: channels as c_int, rate: rate as c_int };
        // SAFETY: the player lives in a box as long as the stream.
        unsafe {
            let stream = (self.api.OpenAudioDeviceStream)(id, &spec, Some(more), &mut *player as *mut Player as P);
            if stream.is_null() {
                return Err(self.error());
            }
            let (mut now, mut at_once) = (has, at_once);
            (self.api.GetAudioDeviceFormat)((self.api.GetAudioStreamDevice)(stream), &mut now, &mut at_once);
            let out = Output { sdl: self, stream, _player: player, channels, device: (has.channels.max(0) as usize, now.rate.max(0) as u32, at_once.max(0) as u32), name: text((self.api.GetAudioDeviceName)(id)) };
            if !(self.api.ResumeAudioStreamDevice)(stream) {
                return Err(self.error());
            }
            Ok(out)
        }
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: the stream opened here, gone once; no call of `more` is under way or comes after this.
        unsafe { (self.sdl.api.DestroyAudioStream)(self.stream) };
    }
}
