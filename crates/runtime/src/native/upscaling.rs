//! Where DLSS, FSR and XeSS come into the engine's frame. (What they are and how they are called: `crate::gpu::upscale`.)
//!
//! The engine finishes each picture a frame late: exposure, bloom, depth of field and all else that is done to the picture of one
//! frame stand at the beginning of the next one's list, which shows it at its end. Motion and depth exist twice, so those of the
//! picture are still there. An upscaler at the game's own size takes the scene right there, before the first of these effects, as its
//! makers want it: light as it is, with the motion, the depth and the jitter of its own frame. The game's smoothing is left out then.
//! While the game draws smaller than it shows, the finished picture is scaled in the place of the game's own last draw.

use super::layer::Layer;
use super::{device, log, things};
use crate::gpu::upscale::{self, Inputs, Tex};
use frame::{Bound, Resource, TextureDesc, bind};
use gpu::{Access, Extras, Format, FormatClass, ImageKind, Raw, Region, ViewKind};
use parking_lot::Mutex;
use std::ffi::{CString, c_void};
use std::sync::Arc;
use std::sync::atomic::Ordering::*;

/// What some of the game's programs are to us. They are known by the sum of their file (`things::name_of`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Any,
    /// The first thing done to a finished scene: its brightness is taken.
    Brightness,
    /// The first two steps of the game's smoothing: where edges are, and how much is blended there.
    Edges,
    /// Puts a picture into a target as it is: the last step before the interface.
    Sprite,
}

pub fn role(sum: u64) -> Role {
    match sum {
        0xb27e_eaff_2595_f032 => Role::Brightness,
        0xa2ac_d326_4620_8d25 | 0xcf9a_3d36_4148_03d6 | 0x2065_3d20_3df7_c885 | 0x1883_809b_5050_567c | 0x5dc8_24da_1234_d381 => Role::Edges,
        0x87a4_a068_f6ce_ca62 => Role::Sprite,
        _ => Role::Any,
    }
}

/// What belongs to the scene of one frame.
#[derive(Clone, Copy)]
struct Scene {
    frame: u64,
    motion: &'static Resource,
    depth: &'static Resource,
    jitter: (f32, f32),
}

#[derive(Default)]
pub struct State {
    /// Of the frame under way and the one before.
    scenes: [Option<Scene>; 2],
    /// The picture this frame finishes has been smoothed already.
    smoothed: bool,
    /// Where they write: the scene's light, or a finished picture.
    out: [Option<Arc<Resource>>; 2],
}

/// The jitter of the next frame's scene, decided before it is recorded.
pub fn next_frame(l: &mut Layer) {
    l.upscaling.smoothed = false;
    if upscale::active() {
        let (_, full) = sizes();
        let ratio = full.0 as f32 / sizes().0.0.max(1) as f32;
        upscale::advance_jitter(l.frame as u32, ratio);
    }
}

/// The scene's size and the picture's.
fn sizes() -> ((u32, u32), (u32, u32)) {
    let full = crate::gpu::RENDER_SIZE.load(Relaxed);
    (crate::gpu::scene_size(), ((full >> 32) as u32, full as u32))
}

/// A draw into the scene's surfaces (five or more, the last one motion): whose motion and depth they are.
pub fn surfaces(l: &mut Layer, motion: &'static Resource, depth: &'static Resource) {
    if l.upscaling.scenes[0].is_some_and(|s| s.frame == l.frame) || motion.texture.is_none_or(|t| t.format.0 != 34) {
        return;
    }
    let b = crate::gpu::JITTER.load(Relaxed);
    let jitter = if b == 0 { (0.0, 0.0) } else { (f32::from_bits((b >> 32) as u32), f32::from_bits(b as u32)) };
    l.upscaling.scenes = [Some(Scene { frame: l.frame, motion, depth, jitter }), l.upscaling.scenes[0]];
}

/// The effects on the last frame's scene begin: an upscaler smooths it first.
pub fn scene_done(l: &mut Layer, light: &'static Resource) {
    let (size, full) = sizes();
    if !upscale::active() || size != full {
        return;
    }
    let Some(s) = l.upscaling.scenes[0].filter(|s| s.frame + 1 == l.frame) else { return };
    match run(l, light, s, size, size, false) {
        Ok(out) => {
            let g = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
            l.rec.copy_image(light, g, out, g);
            l.upscaling.smoothed = true;
        }
        Err(e) => l.say(format!("no upscaler on the scene: {e}")),
    }
}

/// Whether a draw of the game's smoothing is left out.
pub fn leaves_out(l: &Layer, role: Role) -> bool {
    role == Role::Edges && l.upscaling.smoothed
}

/// The game's last draw scales its picture to the size shown: an upscaler does it. True: it is done.
pub fn scales(l: &mut Layer, picture: &'static Resource, to: &'static Resource) -> bool {
    let (size, full) = sizes();
    if !upscale::active() || size == full || picture.texture.is_none_or(|t| (t.width, t.height) != size) || to.texture.is_none_or(|t| (t.width, t.height) != full) {
        return false;
    }
    let Some(s) = l.upscaling.scenes.iter().flatten().find(|s| s.frame + 1 == l.frame).copied() else { return false };
    match run(l, picture, s, size, full, true) {
        Ok(out) => {
            let g = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [full.0, full.1, 1] };
            l.rec.copy_image(to, g, out, g);
            true
        }
        Err(e) => {
            l.say(format!("no upscaler on the picture: {e}"));
            false
        }
    }
}

/// An image as the vendors' libraries want it, in the layout the recording brings it into.
fn tex(r: &'static Resource, stored: bool) -> Result<Tex, String> {
    let (i, t) = (r.image().ok_or("a buffer")?, r.texture.ok_or("a buffer")?);
    let format = if stored { t.format } else { t.format.color() };
    let k = frame::ViewKey {
        kind: ViewKind::D2,
        format,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
        usage: if stored { gpu::usage::STORAGE } else { gpu::usage::SAMPLED } as u8,
        swizzle: gpu::IDENTITY,
    };
    let v = r.view(device().gpu, &k)?;
    let (image, format, usage) = i.raw();
    let aspect_mask = if r.is_depth() { ash::vk::ImageAspectFlags::DEPTH } else { ash::vk::ImageAspectFlags::COLOR };
    Ok(Tex {
        image,
        view: v.raw(),
        range: ash::vk::ImageSubresourceRange { aspect_mask, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format,
        size: (t.width, t.height),
        usage,
        layout: if stored { ash::vk::ImageLayout::GENERAL } else { ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL },
    })
}

/// Records the chosen upscaler. Returns where it writes.
fn run(l: &mut Layer, picture: &'static Resource, s: Scene, from: (u32, u32), to: (u32, u32), finished: bool) -> Result<&'static Resource, String> {
    let i = finished as usize;
    if l.upscaling.out[i].as_ref().is_none_or(|r| r.texture.is_none_or(|t| (t.width, t.height) != to)) {
        let format = if finished { Format::RGBA8 } else { Format::RGBA16F };
        let d = TextureDesc { kind: ImageKind::D2, format, width: to.0, height: to.1, depth: 1, layers: 1, mips: 1, samples: 1, bind: bind::UNORDERED | bind::SHADER, cube: false };
        debug_assert!(format.class() == FormatClass::Color);
        if let Some(old) = l.upscaling.out[i].replace(device().texture(d, None)?) {
            device().bury(old);
        }
    }
    // SAFETY: buried above before it goes.
    let out: &'static Resource = unsafe { &*Arc::as_ptr(l.upscaling.out[i].as_ref().expect("an image")) };
    let inputs = Inputs {
        color: tex(picture, false)?,
        depth: tex(s.depth, false)?,
        velocity: tex(s.motion, false)?,
        output: tex(out, true)?,
        in_width: from.0,
        in_height: from.1,
        width: to.0,
        height: to.1,
        ldr: finished,
        jitter: Some(s.jitter),
    };
    l.rec.other(&[(picture, Access::Read), (s.depth, Access::Read), (s.motion, Access::Read), (out, Access::Others)], move |c| {
        let mut done = false;
        c.lend(|cmd| done = upscale::record(cmd, &inputs));
        if !done {
            // (It has said why, and isn't chosen any more: this one picture as it was.)
            if let (Some(a), Some(b)) = (picture.image(), out.image()) {
                let part = |size: (u32, u32)| Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
                c.image(a, Access::Read, Access::CopyFrom);
                c.image(b, Access::Others, Access::CopyTo);
                c.barriers();
                c.blit(a, &part(from), b, &part(to), true);
                c.image(a, Access::CopyFrom, Access::Read);
                c.image(b, Access::CopyTo, Access::Others);
                c.barriers();
            }
        }
    });
    Ok(out)
}

/// A sampler's level of detail while the game draws smaller than it shows: sharper, as the upscalers want it.
pub fn bias() -> f32 {
    upscale::mip_bias()
}

// --- What they want of the device ---------------------------------------------------------------------------------------------

/// Features by their structures, kept for as long as the device is being opened.
#[derive(Default)]
struct Wanted {
    f10: ash::vk::PhysicalDeviceFeatures2<'static>,
    f11: ash::vk::PhysicalDeviceVulkan11Features<'static>,
    f12: ash::vk::PhysicalDeviceVulkan12Features<'static>,
    f13: ash::vk::PhysicalDeviceVulkan13Features<'static>,
    extensions: Vec<CString>,
}

#[derive(Default)]
pub struct Wishes(Mutex<Option<Box<Wanted>>>);
// SAFETY: structures of numbers; their pointers are null.
unsafe impl Sync for Wishes {}

impl Wishes {
    fn with<R>(&self, i: &ash::Instance, p: ash::vk::PhysicalDevice, f: impl FnOnce(&Wanted) -> R) -> R {
        let mut g = self.0.lock();
        let w = g.get_or_insert_with(|| {
            let n = upscale::device_needs(i, p);
            let mut w = Box::<Wanted>::default();
            upscale::apply_features(&mut w.f10.features, &mut w.f11, &mut w.f12, &mut w.f13, &n);
            w.extensions = n.extensions;
            w
        });
        f(w)
    }
}

impl Extras for Wishes {
    fn instance(&self, have: &[ash::vk::ExtensionProperties]) -> Vec<CString> {
        upscale::instance_extensions(have)
    }
    fn device(&self, i: &ash::Instance, p: ash::vk::PhysicalDevice) -> Vec<CString> {
        self.with(i, p, |w| w.extensions.clone())
    }
    fn features(&self, i: &ash::Instance, p: ash::vk::PhysicalDevice) -> Vec<(ash::vk::StructureType, *const c_void)> {
        self.with(i, p, |w| {
            vec![
                (w.f10.s_type, &raw const w.f10 as *const c_void),
                (w.f11.s_type, &raw const w.f11 as *const c_void),
                (w.f12.s_type, &raw const w.f12 as *const c_void),
                (w.f13.s_type, &raw const w.f13 as *const c_void),
            ]
        })
    }
    fn opened(&self, raw: &Raw, family: u32) {
        upscale::device_created(raw.instance, raw.physical, raw.device, family, 1);
        log(0, "the upscalers know the device");
    }
}

/// The first texture a program is given.
pub fn first_texture(slots: u64, slot: u8) -> Option<&'static Resource> {
    // SAFETY: a slot of one of the engine's contexts.
    let o: u64 = unsafe { super::patch::rd(slots + slot as u64 * 8) };
    if o == 0 {
        return None;
    }
    match &things::of(super::js::Obj(o)).what {
        things::What::Shown(s) => Some(s.resource()),
        _ => None,
    }
}

/// Nothing bound. (For drawings of our own.)
pub const NOTHING: Bound = Bound::NONE;
