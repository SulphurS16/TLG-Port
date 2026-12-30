//! What this PC offers for the settings (`tlg_config::Here`): its cards, screens and sound devices, the upscalers there is a library for,
//! what a first start picks. The game's pages show it, and the launcher reads it from `this-pc.txt`, which every start writes anew and
//! `--this-pc` writes without a game or a window.

use parking_lot::Mutex;
use tlg_config::Here;

static HERE: Mutex<Option<Here>> = Mutex::new(None);

/// What there is, asked for through an open card.
fn ask(g: &gpu::Gpu) -> Here {
    use upscale::Method;
    let raw = g.raw();
    // SAFETY: plain questions to the instance the card was opened with.
    let cards = unsafe { raw.instance.enumerate_physical_devices().unwrap_or_default().into_iter().map(|p| raw.instance.get_physical_device_properties(p)).collect::<Vec<_>>() };
    let named = |p: &ash::vk::PhysicalDeviceProperties| p.device_name_as_c_str().ok().map(|n| n.to_string_lossy().into_owned());
    let can = |m| upscale::available(m).is_ok();
    // (What is still in DLSS's way on a card that can do it: NVIDIA's file, or that it couldn't start.)
    let (rtx, there, failed) = (g.caps.name.contains("RTX"), upscale::has_dlss(), crate::native::opening::dlss_failed());
    let able = there && (can(Method::Dlss) || rtx && upscale::refused(Method::Dlss).is_some());
    Here {
        // (Not the processor drawing by itself.)
        cards: cards.iter().filter(|p| p.device_type != ash::vk::PhysicalDeviceType::CPU).filter_map(named).collect(),
        dlss: able && !failed,
        dlss_file: rtx && !there,
        dlss_failed: able && failed,
        fsr: can(Method::Fsr),
        xess: can(Method::Xess),
        rays: g.caps.rays,
        reflex: g.caps.reflex,
        anti_lag: g.caps.anti_lag,
        ..rest()
    }
}
/// What needs no card.
fn rest() -> Here {
    let has = |code: &str| crate::hle::kernel::fs::host_path_existing(&format!("/app0/trico_{code}.psarc")).is_some();
    let languages = tlg_config::settings::Language::available(has).into_iter().map(|(l, _, c)| (l.key().to_string(), tlg_config::settings::variant_label(c).to_string())).collect();
    Here { sound: crate::audio::devices(), first: crate::pc_auto::known(), screens: tlg_config::screens::list(), languages, ..Here::default() }
}

fn note(h: &Here, p: &tlg_config::paths::Paths) {
    let (to, text) = (p.this_pc(), h.text());
    if files::read(&to).ok().flatten().as_deref() == Some(&text) {
        // (Asked again only when another version of the game would say more: it is as new as this one now.)
        let _ = std::fs::OpenOptions::new().append(true).open(&to).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    } else if let Err(e) = files::replace(&to, text.as_bytes()) {
        crate::warn!("what this PC offers: {}: {e}", to.display());
    }
}

/// Asks again, on a thread of its own: at the start, and as the player opens the settings (screens and sound devices come and go).
pub fn look() {
    let _ = std::thread::Builder::new().name("this PC".into()).spawn(|| {
        let h = ask(crate::native::device().gpu);
        if let Some(p) = crate::config::try_paths().filter(|_| HERE.lock().is_none()) {
            note(&h, p);
        }
        *HERE.lock() = Some(h);
    });
}

/// What was found last. (Before that, a moment after the start: nothing special.)
pub fn here() -> Here {
    HERE.lock().clone().unwrap_or_default()
}

/// DLSS can be chosen from now on, or couldn't start.
pub fn dlss(fine: bool) {
    if let Some(h) = HERE.lock().as_mut() {
        (h.dlss, h.dlss_file, h.dlss_failed) = (fine, false, !fine);
    }
}

/// `--this-pc`: the same without a game or a window.
pub fn this_pc(p: &tlg_config::paths::Paths) {
    crate::layers::prepare(false);
    crate::native::upscaling::find_libraries();
    crate::pc_auto::measure();
    let h = match crate::native::opening::open(false, "") {
        Ok(g) => {
            upscale::attach(g);
            ask(g)
        }
        Err(e) => Here { no_card: Some(e), ..rest() },
    };
    note(&h, p);
}
