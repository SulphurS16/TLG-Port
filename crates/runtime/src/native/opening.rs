//! The graphics card is opened, with what the upscalers' libraries ask of the device where that goes. The game, the preparation of its shaders and the look at this PC all do it here.
//!
//! **NVIDIA's driver starts CUDA in the one call that makes the device** when it is asked for what DLSS needs, and wants a large piece of addresses for that (`mem::with_room_for_dlss`). Where it finds none it refuses the
//! device, or the program ends inside it. Neither is a reason not to play:
//! * A device that can't be made with all that is asked for is made with less, at once and on the same card: without DLSS first, then without XeSS. FSR asks for nothing and always stays.
//! * A program that ended in that call leaves a note, and every start after it goes without DLSS, until the driver or the port is another one or the player chooses DLSS again (`tlg_config::trials`). The launcher's own looks at
//!   this PC come before the game, so that it is one of them that ends there, unseen.
//!
//! DLSS stays in the lists, which say that it couldn't start, and FSR works in its place (`upscaling::next_frame`).
//!
//! (After another port, `crates/runtime/src/render/upscale.rs`, 11f11376, which two players with an RTX 50 said DLSS works with.)

use super::log;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, Ordering::*};
use tlg_config::trials::Trials;
use upscale::Method;

static WISHES: upscale::Wishes = upscale::Wishes { making, less };
/// What NVIDIA's library asks for and nothing else here does: with it the driver starts CUDA.
const CUDA: &CStr = c"VK_NVX_binary_import";
/// The device was made with what DLSS asks for, or is being made so.
static WITH_DLSS: AtomicBool = AtomicBool::new(false);
/// The player has chosen DLSS again since it couldn't start.
static AGAIN: AtomicBool = AtomicBool::new(false);

fn trials() -> Trials {
    super::upscaling::paths().dlss_trials()
}
/// The driver and the port, which decide whether it goes.
fn who() -> String {
    format!("{}, {}", upscale::dlss::driver(), tlg_config::VERSION)
}

/// Opens the card: the one that is `card` (a part of its name or its number), or the best one.
pub fn open(validate: bool, card: &str) -> Result<&'static gpu::Gpu, String> {
    if upscale::dlss::has_ngx() {
        if trials().ended(&who()) {
            leave_out(Method::Dlss, "an earlier start ended inside the graphics driver with it");
        } else if !crate::mem::room_for_dlss() {
            log(1, &format!("DLSS finds no room, in GiB: {}", crate::mem::below()));
            leave_out(Method::Dlss, "something else in this process holds the place in memory NVIDIA's driver needs for it");
            trials().refused(&who());
        }
    }
    let r = gpu::Gpu::new(&[], validate, card, Some(&WISHES));
    crate::mem::give_up_dlss_room();
    if r.is_ok() && WITH_DLSS.load(Relaxed) {
        trials().works();
    }
    r
}

fn leave_out(m: Method, why: &str) {
    log(1, &format!("{} is left out: {why}", m.vendor_name()));
    upscale::refuse(m, why);
}

/// Around the call that makes the device: what DLSS needs is kept free up to here, for this call and nothing before it.
fn making(with: &[&CStr], make: &mut dyn FnMut()) {
    let dlss = with.contains(&CUDA);
    WITH_DLSS.store(dlss, Relaxed);
    if !dlss {
        return make();
    }
    let _under_way = trials().begin(&who());
    // To try it out: `TLG_DLSS_DEVICE=refuse` is a driver that says no, `crash` one that ends the program, `hold` time to end it from outside.
    match std::env::var("TLG_DLSS_DEVICE").as_deref() {
        Ok("refuse") => return,
        Ok("crash") => std::process::abort(),
        Ok("hold") => std::thread::sleep(std::time::Duration::from_secs(30)),
        _ => {}
    }
    crate::mem::with_room_for_dlss(make);
    log(0, &crate::mem::dlss_block().map_or("DLSS: NVIDIA's driver took no large place in memory".into(), |(at, n)| format!("DLSS: NVIDIA's driver has its place in memory, {:.2} GiB at {at:#x}", n as f64 / (1u64 << 30) as f64)));
}

/// The device couldn't be made: the one that asks for the most is left out next, NVIDIA's, then Intel's.
fn less(why: &str) -> bool {
    if WITH_DLSS.swap(false, Relaxed) {
        log(1, &format!("no device with what DLSS asks for ({why}), what lies below the game's memory in GiB: {}", crate::mem::below()));
        leave_out(Method::Dlss, "the graphics driver refused the device with it");
        trials().refused(&who());
        return true;
    }
    if upscale::asks(Method::Xess) {
        leave_out(Method::Xess, why);
        return true;
    }
    false
}

/// Whether DLSS can run on the device as it was made. Else only the next start can try it.
pub fn ready_for_dlss() -> bool {
    WITH_DLSS.load(Relaxed)
}
/// Whether it couldn't start, and nobody has chosen it again since.
pub fn dlss_failed() -> bool {
    !AGAIN.load(Relaxed) && (upscale::refused(Method::Dlss).is_some() || super::upscaling::failed(Method::Dlss))
}
/// It could have run on this device, and didn't get any further.
pub fn dlss_stopped() {
    if upscale::available(Method::Dlss).is_ok() {
        AGAIN.store(false, Relaxed);
        trials().refused(&who());
        crate::pc_here::dlss(false);
    }
}
/// The player chose it again: what came of it before is forgotten. Whether it can be tried at once.
pub fn dlss_again() -> bool {
    AGAIN.store(true, Relaxed);
    trials().again();
    crate::pc_here::dlss(true);
    ready_for_dlss()
}
