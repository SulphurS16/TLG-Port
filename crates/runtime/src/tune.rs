//! Settings for comparing within one run: their first values come from the environment, `tune <name> <value>` on the control channel
//! changes them while the game runs.

use std::sync::atomic::{AtomicI64, Ordering};

/// (Not in use any more: how a semaphore's signal woke its waiters.)
pub const SEMA_WAKE: usize = 0;
/// Pause instructions a contended guest mutex spins before parking
/// (`TLG_MUTEX_SPINS`, 4000; ~140 cycles each on the laptop's CPU; 400 with 8
/// or fewer logical processors, `thread::apply_cpu_budget`).
pub const MUTEX_SPINS: usize = 1;
/// (Not in use any more: how often the render-kick job looked whether ps4render had taken its scene.)
pub const KICK_WAIT: usize = 2;
/// Pause instructions between clock reads in the helper threads' spin
/// loops (`TLG_SPIN_PAUSES`, 1): a performance-counter read and its 128-bit
/// division cost more than a pause, also to the core's other hyperthread.
pub const SPIN_PAUSES: usize = 3;
/// The HR-timer thread's last stretch before a deadline (`TLG_HRT_SPIN`, -1;
/// 0 with 8 or fewer logical processors, `thread::apply_cpu_budget`):
/// 1 spins it (a condvar wait to ~1.5 ms before, then a spin), 0 only
/// sleeps (Windows sleeps wake on a 0.5 ms grid: a 100 us timer fires after
/// ~500 us), -1 spins when the frame rate may exceed the game's 30 fps limit
/// (`equeue::precise_timers`). The title's engine polls with 100 us timers in
/// its waits (~6,000-14,000 per second): late ones held the cave at ~57 fps
/// uncapped on a fast desktop, ~65 with precise ones (LOG: the game's own
/// frame on the desktop); the spin costs ~0.5 core.
pub const HRT_SPIN: usize = 4;
/// Guest threads of SceKernel priority at or above (numerically at most)
/// this run above normal on the host, as the renderer's own (`TLG_GUEST_PRIO`,
/// 256; 0: all normal): the title's sound mixer (`sndx_out_thread`) and
/// render submission ask for 256, its job workers for 552, as the PS4
/// schedules them. Applied when a thread starts and to every thread on
/// `tune guest_prio`; an in-run A/B at the 31% clamp measured no difference
/// in underruns or fps (LOG: Playtest of 0.3.1).
pub const GUEST_PRIO: usize = 5;
/// Guest threads start with the PS4's floating-point state: MXCSR 0x9FC0
/// (exceptions masked, flush-to-zero, denormals-are-zero) and x87 control
/// word 0x037F, the default environment of the title's own libc
/// (`__fe_dfl_env` in libc.prx), where Windows starts threads with 0x1F80
/// (denormals kept, and ~100 times slower) and 0x027F (`TLG_PS4_FPU`, 1).
pub const PS4_FPU: usize = 6;
/// Flips no closer than the title's flip rate allows (`TLG_FRAME_CAP`; -1 =
/// settings.txt `frame_cap`, 1 on, 0 off: development measurements above
/// the game's own rate; 60: the 60 fps limit, the game's time step snapped
/// to 1/60 s - `pacing::frame_cap`).
pub const FRAME_CAP: usize = 7;
/// Raw mouse motion goes into the game camera's pending turn as it arrives
/// (`TLG_MOUSE_DIRECT`, 1; 0: at the game's pad reads, one a frame, as
/// before - for A/Bs; `input::mouse_motion`).
pub const MOUSE_DIRECT: usize = 8;
/// The NGS2 mixer's lanes in vector form (`TLG_NGS2_VEC`, 1): the matrix
/// and direct mixes over all eight lanes with a mask, a voice's filter
/// bands in one pass (0: the lane loops and band-by-band passes before;
/// the same output bit for bit).
pub const NGS2_VEC: usize = 9;
/// Measurement only: NGS2 voice routing as before 0.3.3 (`TLG_NGS2_COMPAT`,
/// 0; bit mask): 1 = a killed sampler voice keeps its patches, 2 = voice
/// ports 4-7 take port & 3's volume and matrix.
pub const NGS2_COMPAT: usize = 10;
/// NGS2 click guards (`TLG_NGS2_FADES`, 3): bit 0, sampler voices fade in
/// over 64 samples at PLAY and a voice stopped or killed while playing ends
/// with its next 64 samples faded out; bit 1, changes of a port's levels
/// (volume x matrix) ramp across the next grain.
pub const NGS2_FADES: usize = 11;
/// The NGS2 mixer computes with flush-to-zero and denormals-are-zero set
/// whatever the calling thread's MXCSR (`TLG_NGS2_FTZ`, 1; Windows' initial
/// 0x1F80 has neither, `ps4_fpu` sets both): the reverbs' and filters'
/// decaying tails reach subnormal values, which the CPU handles ~100 times
/// slower (values below 1e-38: no audible difference). The thread's MXCSR is
/// restored when the call returns.
pub const NGS2_FTZ: usize = 12;
/// The NGS2 mixer skips what silence passes through unchanged
/// (`TLG_NGS2_IDLE`, 1): the mixing of silent voice outputs, a submixer's
/// filters on silent input while they have no state left (silence out, bit
/// for bit), and reverbs and delays on silent input once their state has
/// died away under -180 dB (it is then cleared).
pub const NGS2_IDLE: usize = 13;
/// The NGS2 mixer's helper thread (`TLG_NGS2_THREADS`, 1): with 8 or more
/// sampler voices playing, a second thread renders every other one
/// (decoding, envelope, filters, peak) while the rendering thread does the
/// rest; the routing stays in the voices' order (the same mix bit for bit).
pub const NGS2_THREADS: usize = 14;
/// NGS2 reverb racks (`TLG_NGS2_REV8`, 3): bit 0, a late reverb of its own
/// in every output channel but the LFE (else FL and FR only); bit 1, the
/// input as the non-LFE channels' sum / sqrt(2 x their number) (else the
/// mean of all channels).
pub const NGS2_REV8: usize = 15;
/// Measurement only: the wet output of NGS2 reverb racks scaled by this many
/// dB (`TLG_REV_DB`, 0), for comparing reverb levels with a PS4 recording.
pub const REV_DB: usize = 16;
/// Measurement only: with N > 0 the reverb output gain cycles through 0,
/// +12, +18 and +24 dB (on top of `rev_db`), then 0 dB with voice ports 4-7
/// taking port & 3's volume and matrix (as before they had their own), in
/// windows of N seconds of rendered audio, each window's start logged with
/// its frame in the audio dump (`TLG_REV_AB`, 0).
pub const REV_AB: usize = 17;
/// A thread that polls with the engine's 100 us timers tries again after a fraction of a microsecond, then after longer and longer pauses, before it waits for a timer
/// (`TLG_HRT_FAST`, 1; 0: each poll by a timer): `equeue`, "Poll".
pub const HRT_FAST: usize = 18;
/// How many of the game's threads may wait awake at once for a moment before they sleep (`sync`; `TLG_SYNC_AWAKE`, -1: a third of what runs at once; 0: none).
pub const SYNC_AWAKE: usize = 19;
/// How many microseconds each of them does so at most (`TLG_SYNC_FOR`, 20).
pub const SYNC_FOR: usize = 20;

const TABLE: [(&str, &str, i64); 21] = [
    ("sema_wake", "TLG_SEMA_WAKE", 1),
    ("mutex_spins", "TLG_MUTEX_SPINS", 4000),
    ("kick_wait", "TLG_KICK_WAIT", 100),
    ("spin_pauses", "TLG_SPIN_PAUSES", 1),
    ("hrt_spin", "TLG_HRT_SPIN", -1),
    ("guest_prio", "TLG_GUEST_PRIO", 256),
    ("ps4_fpu", "TLG_PS4_FPU", 1),
    ("frame_cap", "TLG_FRAME_CAP", -1),
    ("mouse_direct", "TLG_MOUSE_DIRECT", 1),
    ("ngs2_vec", "TLG_NGS2_VEC", 1),
    ("ngs2_compat", "TLG_NGS2_COMPAT", 0),
    ("ngs2_fades", "TLG_NGS2_FADES", 3),
    ("ngs2_ftz", "TLG_NGS2_FTZ", 1),
    ("ngs2_idle", "TLG_NGS2_IDLE", 1),
    ("ngs2_threads", "TLG_NGS2_THREADS", 1),
    ("ngs2_rev8", "TLG_NGS2_REV8", 3),
    ("rev_db", "TLG_REV_DB", 0),
    ("rev_ab", "TLG_REV_AB", 0),
    ("hrt_fast", "TLG_HRT_FAST", 1),
    ("sync_awake", "TLG_SYNC_AWAKE", -1),
    ("sync_for", "TLG_SYNC_FOR", 20),
];
const UNSET: i64 = i64::MIN;
static VALUES: [AtomicI64; TABLE.len()] = [const { AtomicI64::new(UNSET) }; TABLE.len()];

pub fn get(i: usize) -> i64 {
    let v = VALUES[i].load(Ordering::Relaxed);
    if v != UNSET {
        return v;
    }
    let (_, env, default) = TABLE[i];
    let v = std::env::var(env).ok().and_then(|s| s.parse().ok()).unwrap_or(default);
    VALUES[i].store(v, Ordering::Relaxed);
    v
}

/// Sets `i`'s value for this run unless its environment variable gives one
/// (defaults that depend on the machine, decided at start).
pub fn set_default(i: usize, value: i64) {
    let (_, env, _) = TABLE[i];
    if std::env::var(env).ok().and_then(|s| s.parse::<i64>().ok()).is_none() {
        VALUES[i].store(value, Ordering::Relaxed);
    }
}

pub fn set(name: &str, value: &str) -> Result<(), String> {
    let i = TABLE.iter().position(|t| t.0 == name).ok_or_else(|| format!("unknown tunable '{name}' (known: {})", TABLE.map(|t| t.0).join(", ")))?;
    let v: i64 = value.parse().map_err(|_| format!("tune {name}: '{value}' is not an integer"))?;
    VALUES[i].store(v, Ordering::Relaxed);
    if i == SYNC_AWAKE || i == SYNC_FOR {
        awake();
    }
    Ok(())
}

/// Tells `sync` how many threads may wait awake, and for how long.
pub fn awake() {
    let n = get(SYNC_AWAKE);
    sync::few_awake(if n < 0 { (cores::count() as u32 / 3).max(1) } else { n as u32 });
    sync::awake_for(get(SYNC_FOR).clamp(0, 1000) as u32);
}
