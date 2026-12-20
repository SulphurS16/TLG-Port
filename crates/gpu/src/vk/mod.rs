//! The layer on Vulkan 1.3.

mod commands;
mod fault;
mod memory;
mod pipeline;
mod query;
mod rays;
mod resources;
mod side;
mod swapchain;

pub use commands::{Barriers, Commands, Pass, Submission, set_again};
pub use memory::{MappedRange, Memory};
pub use pipeline::{Module, Part, Pipeline};
pub use query::Query;
pub use rays::{Build, Tree, TreeBuild, TreeSize, Triangles};
/// What one piece of work on the device signals and another waits for.
pub type Semaphore = vk::Semaphore;
pub use resources::{Buffer, Image, Texels, View};
pub use side::BESIDE;
pub use swapchain::{Present, Presented, Surface, Swapchain};

use crate::{Caps, gpu_log};
use ash::{khr, vk};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicU64, Ordering::*};

/// The device. Made once and kept for the program's life, so everything holds a plain reference to it.
pub struct Gpu {
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) pdev: vk::PhysicalDevice,
    pub(crate) dev: ash::Device,
    pub(crate) push: khr::push_descriptor::Device,
    pub(crate) swap: khr::swapchain::Device,
    /// Only to be called with `Caps::rays`.
    pub(crate) trees: khr::acceleration_structure::Device,
    pub(crate) dynamic: ash::ext::extended_dynamic_state3::Device,
    /// Only to be called with `Caps::conditional`.
    pub(crate) conditional: ash::ext::conditional_rendering::Device,
    pub(crate) surface: khr::surface::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub(crate) debug_dev: Option<ash::ext::debug_utils::Device>,
    queue: Mutex<vk::Queue>,
    pub(crate) family: u32,
    /// A queue for compute work beside drawing, where the device has one.
    pub(crate) side: Option<side::Side>,
    pub caps: Caps,
    pub(crate) memory: memory::Allocator,
    pub(crate) table: resources::Table,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) cache: vk::PipelineCache,
    pub(crate) queries: query::Queries,
    /// Counts submissions: its value is the last one the device finished.
    timeline: vk::Semaphore,
    submitted: AtomicU64,
    finished: AtomicU64,
    /// What to free once the device has passed a submission.
    garbage: Mutex<VecDeque<(u64, Garbage)>>,
    free_commands: Mutex<Vec<(u64, commands::Recorder)>>,
    /// Recordings begun ahead by the cleaner.
    ready_commands: Mutex<Vec<commands::Recorder>>,
    /// Asks the cleaner to look what the device is done with.
    clean: (Mutex<bool>, Condvar),
    pub(crate) fault: fault::Fault,
}

// SAFETY: Vulkan's objects may be used from any thread; those that need one user at a time are behind locks.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// What libraries of other makers want of a device before it is opened (`Gpu::new`): given where it has it.
pub trait Extras {
    /// Of those the system offers.
    fn instance(&self, have: &[vk::ExtensionProperties]) -> Vec<CString>;
    fn device(&self, i: &ash::Instance, p: vk::PhysicalDevice) -> Vec<CString>;
    /// Structures of features by their type, alive as long as the library.
    fn features(&self, i: &ash::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const std::ffi::c_void)>;
    /// The device is open: its family of queues that draws, with one queue.
    fn opened(&self, _raw: &Raw, _family: u32) {}
}
pub struct Raw<'a> {
    pub instance: &'a ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: &'a ash::Device,
}

pub(crate) enum Garbage {
    Image(vk::Image, Memory),
    View(vk::ImageView, u32, u32),
    /// With its address.
    Buffer(vk::Buffer, Memory, u32, u64),
    /// A buffer seen as texels: to read, to write.
    Texels(vk::BufferView, u32, u32),
    Pipeline(vk::Pipeline, Vec<std::sync::Arc<Part>>),
    Tree(vk::AccelerationStructureKHR),
    Swapchain(vk::SwapchainKHR, Vec<vk::Semaphore>),
}

/// A structure with one switch, for extensions newer than the bindings.
#[repr(C)]
struct Switch {
    ty: i32,
    next: *mut std::ffi::c_void,
    on: u32,
}
impl Switch {
    fn new(ty: i32) -> Switch {
        Switch { ty, next: std::ptr::null_mut(), on: 0 }
    }
}

pub(crate) fn err<T>(what: &str, r: Result<T, vk::Result>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

unsafe extern "system" fn on_message(sev: vk::DebugUtilsMessageSeverityFlagsEXT, _ty: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT, _u: *mut std::ffi::c_void) -> vk::Bool32 {
    static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());
    // SAFETY: the layer's message, valid during the call.
    let (id, text) = unsafe { ((*d).message_id_number, if (*d).p_message.is_null() { "".into() } else { CStr::from_ptr((*d).p_message).to_string_lossy() }) };
    let mut seen = SEEN.lock();
    let n = match seen.iter_mut().find(|x| x.0 == id) {
        Some(x) => {
            x.1 += 1;
            x.1
        }
        None => {
            seen.push((id, 1));
            1
        }
    };
    drop(seen);
    if n <= 3 {
        gpu_log!(if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) { 2 } else { 1 }, "validation ({n}): {text}");
    }
    vk::FALSE
}

/// Extras this run does without (`GPU_WITHOUT=geometry,robust,...`), to try the fallbacks on a device that has them.
fn without(what: &str) -> bool {
    std::env::var("GPU_WITHOUT").is_ok_and(|v| v.split(',').any(|x| x.trim() == what))
}

/// What of the base path a device lacks, in words.
///
/// # Safety
/// A device of this instance.
unsafe fn lacks(instance: &ash::Instance, p: vk::PhysicalDevice, version: u32) -> Vec<&'static str> {
    if version < vk::API_VERSION_1_3 {
        return vec!["Vulkan 1.3"];
    }
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    // SAFETY: plain queries.
    let pushed = unsafe {
        instance.get_physical_device_features2(p, &mut f2);
        instance.enumerate_device_extension_properties(p).unwrap_or_default().iter().any(|e| e.extension_name_as_c_str() == Ok(khr::push_descriptor::NAME))
    };
    let f = f2.features;
    [
        ("dynamic rendering", f13.dynamic_rendering),
        ("synchronization2", f13.synchronization2),
        ("descriptor indexing", f12.descriptor_indexing),
        ("partially bound descriptors", f12.descriptor_binding_partially_bound),
        ("runtime descriptor arrays", f12.runtime_descriptor_array),
        ("updates after binding", f12.descriptor_binding_sampled_image_update_after_bind & f12.descriptor_binding_storage_buffer_update_after_bind & f12.descriptor_binding_storage_image_update_after_bind & f12.descriptor_binding_uniform_texel_buffer_update_after_bind & f12.descriptor_binding_storage_texel_buffer_update_after_bind),
        ("timeline semaphores", f12.timeline_semaphore),
        ("queries reset by the processor", f12.host_query_reset),
        ("independent blending", f.independent_blend),
        ("block-compressed textures", f.texture_compression_bc),
        ("writes to images of any format", f.shader_storage_image_write_without_format),
        ("tables indexed while drawing", f.shader_sampled_image_array_dynamic_indexing & f.shader_storage_image_array_dynamic_indexing & f.shader_storage_buffer_array_dynamic_indexing),
        ("64-bit integers in shaders", f.shader_int64),
        ("clip distances", f.shader_clip_distance),
        ("pushed descriptors", pushed as vk::Bool32),
    ]
    .iter()
    .filter(|x| x.1 == vk::FALSE)
    .map(|x| x.0)
    .collect()
}

impl Gpu {
    /// Opens a device: the one that is `wanted` (a part of its name or its number, empty for none), or else the best one. `cache`: the
    /// pipeline cache kept from earlier runs.
    pub fn new(cache: &[u8], validate: bool, wanted: &str, extras: Option<&dyn Extras>) -> Result<&'static Gpu, String> {
        // SAFETY: Vulkan's own rules, followed throughout this function.
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"native").engine_name(c"native");
            let have: Vec<vk::ExtensionProperties> = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
            let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut exts: Vec<*const c_char> = Vec::new();
            for n in [khr::surface::NAME, khr::win32_surface::NAME, khr::xlib_surface::NAME, khr::wayland_surface::NAME, ash::ext::metal_surface::NAME, ash::ext::swapchain_colorspace::NAME] {
                if has(n) {
                    exts.push(n.as_ptr());
                }
            }
            // (`GPU_LABELS=1`: names of passes for frame debuggers and profilers, without the validation.)
            let labels = std::env::var("GPU_LABELS").is_ok_and(|v| v == "1");
            let debug = has(ash::ext::debug_utils::NAME) && (validate || labels);
            if debug {
                exts.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let more: Vec<CString> = extras.map(|e| e.instance(&have)).unwrap_or_default();
            for e in &more {
                if has(e) && !exts.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    exts.push(e.as_ptr());
                }
            }
            let mut flags = vk::InstanceCreateFlags::empty();
            if has(khr::portability_enumeration::NAME) {
                exts.push(khr::portability_enumeration::NAME.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            let layer = c"VK_LAYER_KHRONOS_validation".as_ptr();
            let layers: Vec<*const c_char> = if validate && entry.enumerate_instance_layer_properties().unwrap_or_default().iter().any(|l| l.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation")) { vec![layer] } else { vec![] };
            if validate && layers.is_empty() {
                gpu_log!(1, "no validation layer found");
            }
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts).enabled_layer_names(&layers).flags(flags), None).map_err(|e| format!("Vulkan instance: {e}"))?;
            let debug = if debug {
                let d = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                    .pfn_user_callback(Some(on_message));
                d.create_debug_utils_messenger(&info, None).ok().map(|m| (d, m))
            } else {
                None
            };
            // The device: one that has what the base path needs before one that lacks some, a discrete one before an integrated one.
            let wanted = std::env::var("GPU_DEVICE").unwrap_or_else(|_| wanted.to_string()).trim().to_lowercase();
            let mut best: Option<(u32, vk::PhysicalDevice, u32, String, Vec<&str>)> = None;
            for (i, p) in err("devices", instance.enumerate_physical_devices())?.into_iter().enumerate() {
                let props = instance.get_physical_device_properties(p);
                let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
                let missing = lacks(&instance, p, props.api_version);
                let version = |v: u32| format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v));
                let lack = if missing.is_empty() { String::new() } else { format!(", lacks {}", missing.join(", ")) };
                gpu_log!(0, "card {i}: {name} ({:?}, Vulkan {}, driver {:#x}, vendor {:#06x}{lack})", props.device_type, version(props.api_version), props.driver_version, props.vendor_id);
                let fam = instance.get_physical_device_queue_family_properties(p).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
                let Some(fam) = fam else { continue };
                let named = !wanted.is_empty() && (wanted.parse() == Ok(i) || name.to_lowercase().contains(&wanted));
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                } + if named { 100 } else { 0 }
                    + if missing.is_empty() { 10 } else { 0 };
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, p, fam as u32, name, missing));
                }
            }
            let (score, pdev, family, name, missing) = best.ok_or("no graphics card with a Vulkan driver")?;
            if !wanted.is_empty() && score < 100 {
                gpu_log!(1, "no graphics card is called '{wanted}': {name} is taken");
            }
            if !missing.is_empty() {
                return Err(format!("{name} lacks: {}", missing.join(", ")));
            }
            // (One that can compute but not draw: work there runs beside the drawing.)
            let side = instance.get_physical_device_queue_family_properties(pdev).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).filter(|_| !without("beside")).map(|i| i as u32);
            let dev_exts: Vec<vk::ExtensionProperties> = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let dhas = |n: &CStr| dev_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut f_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut f_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut f_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut f_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut f_trees = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut f_rays = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut f_if = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
            let mut f_meet = Switch::new(1000434000); // VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            if dhas(ash::ext::robustness2::NAME) {
                f2 = f2.push_next(&mut f_robust);
            }
            if dhas(ash::ext::custom_border_color::NAME) {
                f2 = f2.push_next(&mut f_border);
            }
            let parts = dhas(ash::ext::graphics_pipeline_library::NAME) && dhas(khr::pipeline_library::NAME) && !without("parts");
            if parts {
                f2 = f2.push_next(&mut f_parts);
            }
            let dynamic = dhas(ash::ext::extended_dynamic_state3::NAME) && !without("dynamic");
            if dynamic {
                f2 = f2.push_next(&mut f_dynamic);
            }
            // (Taken by the upscalers' programs where it is there; the same structure under its first name.)
            const SLOPES: &CStr = c"VK_KHR_compute_shader_derivatives";
            let slopes = dhas(SLOPES);
            if slopes {
                f2 = f2.push_next(&mut f_slopes);
            }
            const RAYS: [&CStr; 3] = [khr::acceleration_structure::NAME, khr::ray_query::NAME, khr::deferred_host_operations::NAME];
            let rays = RAYS.iter().all(|n| dhas(n)) && !without("rays");
            if rays {
                f2 = f2.push_next(&mut f_trees).push_next(&mut f_rays);
            }
            let conditional = dhas(ash::ext::conditional_rendering::NAME) && !without("conditional");
            if conditional {
                f2 = f2.push_next(&mut f_if);
            }
            // (A structure this version of the bindings doesn't know: put in front of the chain by hand.)
            const MEET: &CStr = c"VK_KHR_shader_maximal_reconvergence";
            let meet = dhas(MEET) && !without("reconverge");
            if meet {
                f_meet.next = f2.p_next;
                f2.p_next = &raw mut f_meet as *mut _;
            }
            instance.get_physical_device_features2(pdev, &mut f2);
            let f = f2.features;
            let mut p_float = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p_driver = vk::PhysicalDeviceDriverProperties::default();
            let mut p_parts = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut p_trees = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut p_lanes = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p_sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p_13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p_float).push_next(&mut p_driver).push_next(&mut p_lanes).push_next(&mut p_sizes);
            if rays {
                p2 = p2.push_next(&mut p_trees);
            }
            if parts {
                p2 = p2.push_next(&mut p_parts);
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            let limits = p2.properties.limits;
            {
                // (Not in one chain with the structures it has taken up.)
                let mut p = vk::PhysicalDeviceProperties2::default().push_next(&mut p_13);
                instance.get_physical_device_properties2(pdev, &mut p);
            }
            let name = p2.properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let direct = mem_props.memory_types_as_slice().iter().filter(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)).map(|t| mem_props.memory_heaps[t.heap_index as usize].size).max().unwrap_or(0);
            let robust = f_robust.robust_buffer_access2 != 0 && f_robust.null_descriptor != 0 && !without("robust");
            let caps = Caps {
                driver: format!("{} {}", p_driver.driver_name_as_c_str().unwrap_or(c"?").to_string_lossy(), p_driver.driver_info_as_c_str().unwrap_or(c"?").to_string_lossy()),
                name,
                geometry: f.geometry_shader != 0 && !without("geometry"),
                tessellation: f.tessellation_shader != 0 && !without("tessellation"),
                dual_source: f.dual_src_blend != 0 && !without("dual_source"),
                wide_fill: f.fill_mode_non_solid != 0,
                anisotropy: if f.sampler_anisotropy != 0 { limits.max_sampler_anisotropy } else { 1.0 },
                storage_read_any: f.shader_storage_image_read_without_format != 0,
                flush_denormals: p_float.shader_denorm_flush_to_zero_float32 != 0,
                keep_nan: p_float.shader_signed_zero_inf_nan_preserve_float32 != 0,
                custom_border: f_border.custom_border_color_without_format != 0 && f_border.custom_border_colors != 0 && !without("border"),
                robust,
                uniform_align: limits.min_uniform_buffer_offset_alignment.max(16),
                storage_align: limits.min_storage_buffer_offset_alignment.max(16),
                direct_memory: if without("direct") { 0 } else { direct },
                video_memory: mem_props.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0),
                discrete: instance.get_physical_device_properties(pdev).device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                timestamps_ns: limits.timestamp_period as f64,
                exact_samples: f.occlusion_query_precise != 0,
                parts: parts && f_parts.graphics_pipeline_library != 0 && p_parts.graphics_pipeline_library_fast_linking != 0 && p_parts.graphics_pipeline_library_independent_interpolation_decoration != 0,
                dynamic_clamp: dynamic && f_dynamic.extended_dynamic_state3_depth_clamp_enable != 0 && f.depth_clamp != 0,
                rays: rays && f_trees.acceleration_structure != 0 && f_rays.ray_query != 0 && f12.buffer_device_address != 0,
                scratch_align: (p_trees.min_acceleration_structure_scratch_offset_alignment as u64).max(16),
                lanes: if f13.subgroup_size_control != 0 && p_sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) { (p_sizes.min_subgroup_size, p_sizes.max_subgroup_size) } else { (p_lanes.subgroup_size, p_lanes.subgroup_size) },
                usual_lanes: p_lanes.subgroup_size,
                reconverge: f_meet.on != 0,
                group_memory: limits.max_compute_shared_memory_size,
                texel_align: p_13.uniform_texel_buffer_offset_alignment_bytes.max(p_13.storage_texel_buffer_offset_alignment_bytes).max(1),
                texels: limits.max_texel_buffer_elements,
                mirror_once: f12.sampler_mirror_clamp_to_edge != 0 && !without("mirror_once"),
                conditional: f_if.conditional_rendering != 0,
                budget: dhas(ash::ext::memory_budget::NAME),
                beside: side.is_some(),
            };
            let mut want = vk::PhysicalDeviceFeatures {
                robust_buffer_access: f.robust_buffer_access,
                image_cube_array: f.image_cube_array,
                independent_blend: 1,
                geometry_shader: f.geometry_shader,
                tessellation_shader: f.tessellation_shader,
                dual_src_blend: f.dual_src_blend,
                multi_draw_indirect: f.multi_draw_indirect,
                depth_clamp: f.depth_clamp,
                depth_bias_clamp: f.depth_bias_clamp,
                fill_mode_non_solid: f.fill_mode_non_solid,
                depth_bounds: f.depth_bounds,
                sampler_anisotropy: f.sampler_anisotropy,
                texture_compression_bc: 1,
                occlusion_query_precise: f.occlusion_query_precise,
                vertex_pipeline_stores_and_atomics: f.vertex_pipeline_stores_and_atomics,
                fragment_stores_and_atomics: f.fragment_stores_and_atomics,
                shader_image_gather_extended: f.shader_image_gather_extended,
                shader_storage_image_read_without_format: f.shader_storage_image_read_without_format,
                shader_storage_image_write_without_format: 1,
                shader_sampled_image_array_dynamic_indexing: 1,
                shader_storage_image_array_dynamic_indexing: 1,
                shader_storage_buffer_array_dynamic_indexing: 1,
                shader_clip_distance: 1,
                shader_int64: 1,
                shader_int16: f.shader_int16,
                ..Default::default()
            };
            let mut w13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).maintenance4(f13.maintenance4 != 0).subgroup_size_control(f13.subgroup_size_control != 0).compute_full_subgroups(f13.compute_full_subgroups != 0).shader_demote_to_helper_invocation(f13.shader_demote_to_helper_invocation != 0);
            let mut w12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_indexing(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(f12.descriptor_binding_update_unused_while_pending != 0)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .descriptor_binding_storage_buffer_update_after_bind(true)
                .descriptor_binding_uniform_texel_buffer_update_after_bind(true)
                .descriptor_binding_storage_texel_buffer_update_after_bind(true)
                .sampler_mirror_clamp_to_edge(caps.mirror_once)
                .runtime_descriptor_array(true)
                .shader_uniform_texel_buffer_array_dynamic_indexing(f12.shader_uniform_texel_buffer_array_dynamic_indexing != 0)
                .shader_storage_texel_buffer_array_dynamic_indexing(f12.shader_storage_texel_buffer_array_dynamic_indexing != 0)
                .shader_sampled_image_array_non_uniform_indexing(f12.shader_sampled_image_array_non_uniform_indexing != 0)
                .timeline_semaphore(true)
                .host_query_reset(true)
                .shader_output_layer(f12.shader_output_layer != 0)
                .draw_indirect_count(f12.draw_indirect_count != 0)
                .sampler_filter_minmax(false);
            let mut w11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(f11.shader_draw_parameters != 0);
            let mut w_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(robust).null_descriptor(robust).robust_image_access2(robust && f_robust.robust_image_access2 != 0);
            let mut w_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default().custom_border_colors(caps.custom_border).custom_border_color_without_format(caps.custom_border);
            let mut w_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default().extended_dynamic_state3_depth_clamp_enable(true);
            let mut w_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
            let mut names: Vec<*const c_char> = vec![khr::push_descriptor::NAME.as_ptr()];
            for n in [khr::swapchain::NAME, c"VK_KHR_portability_subset"] {
                if dhas(n) {
                    names.push(n.as_ptr());
                }
            }
            let mut w_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
            if f12.buffer_device_address != 0 {
                w12.buffer_device_address = vk::TRUE;
            }
            // (Structures of yes and no: where asked for and offered, taken. `at` and `n`: the first one's offset and how many.)
            let join = |to: *mut u8, from: *const u8, have: *const u8, at: usize, n: usize| {
                for o in (0..n).map(|i| at + 4 * i) {
                    if std::ptr::read_unaligned(from.add(o) as *const u32) != 0 && std::ptr::read_unaligned(have.add(o) as *const u32) != 0 {
                        std::ptr::write_unaligned(to.add(o) as *mut u32, 1);
                    }
                }
            };
            for (ty, p) in extras.map(|e| e.features(&instance, pdev)).unwrap_or_default() {
                let n = |size: usize| (size - 16) / 4;
                match ty {
                    vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => join(&raw mut want as *mut u8, (p as *const u8).add(16), &raw const f as *const u8, 0, std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => join(&raw mut w11 as *mut u8, p as *const u8, &raw const f11 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan11Features>())),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => join(&raw mut w12 as *mut u8, p as *const u8, &raw const f12 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan12Features>())),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => join(&raw mut w13 as *mut u8, p as *const u8, &raw const f13 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan13Features>())),
                    _ => {}
                }
            }
            let prio = [1.0f32];
            let queues: Vec<_> = [Some(family), side].into_iter().flatten().map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&want).push_next(&mut w11).push_next(&mut w12).push_next(&mut w13);
            if robust {
                names.push(ash::ext::robustness2::NAME.as_ptr());
                info = info.push_next(&mut w_robust);
            }
            if caps.parts {
                names.extend([khr::pipeline_library::NAME.as_ptr(), ash::ext::graphics_pipeline_library::NAME.as_ptr()]);
                info = info.push_next(&mut w_parts);
            }
            if caps.dynamic_clamp {
                names.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
                info = info.push_next(&mut w_dynamic);
            }
            let mut w_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default().compute_derivative_group_quads(f_slopes.compute_derivative_group_quads != 0).compute_derivative_group_linear(f_slopes.compute_derivative_group_linear != 0);
            if slopes {
                names.push(SLOPES.as_ptr());
                info = info.push_next(&mut w_slopes);
            }
            let mut w_if = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
            if caps.conditional {
                names.push(ash::ext::conditional_rendering::NAME.as_ptr());
                info = info.push_next(&mut w_if);
            }
            if caps.budget {
                names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            let mut w_meet = Switch::new(1000434000);
            if caps.reconverge {
                names.push(MEET.as_ptr());
                w_meet.on = 1;
                w_meet.next = info.p_next as *mut _;
                info.p_next = &raw const w_meet as *const _;
            }
            let mut w_trees = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
            let mut w_rays = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            if caps.rays {
                names.extend(RAYS.map(|n| n.as_ptr()));
                info = info.push_next(&mut w_trees).push_next(&mut w_rays);
            }
            if caps.custom_border {
                names.push(ash::ext::custom_border_color::NAME.as_ptr());
                info = info.push_next(&mut w_border);
            }
            // (Why it was lost, should it be.)
            let faults = dhas(ash::ext::device_fault::NAME);
            let mut w_fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            if faults {
                names.push(ash::ext::device_fault::NAME.as_ptr());
                info = info.push_next(&mut w_fault);
            }
            // (What the vendors' libraries ask for beyond that, where the device has it.)
            let more: Vec<CString> = extras.map(|e| e.device(&instance, pdev)).unwrap_or_default();
            for e in &more {
                if dhas(e) && !names.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    names.push(e.as_ptr());
                }
            }
            if names.iter().any(|&p| CStr::from_ptr(p) == ash::ext::mutable_descriptor_type::NAME) {
                info = info.push_next(&mut w_mutable);
            }
            let info = info.enabled_extension_names(&names);
            let dev = instance.create_device(pdev, &info, None).map_err(|e| format!("device: {e}"))?;
            let queue = dev.get_device_queue(family, 0);
            let side = side.map(|f| side::Side::new(&dev, f)).transpose()?;
            let fault = fault::Fault::new(&instance, &dev, faults);
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let timeline = err("timeline", dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None))?;
            let table = resources::Table::new(&dev)?;
            let queries = query::Queries::new(&dev, caps.rays)?;
            let set1 = pipeline::constants_layout(&dev)?;
            let sets = [table.layout, set1];
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
            let layout = err("pipeline layout", dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None))?;
            let cache = match dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(cache), None) {
                Ok(c) => c,
                Err(_) => err("pipeline cache", dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))?,
            };
            gpu_log!(0, "{} ({}), {} MiB, {} MiB written directly", caps.name, caps.driver, caps.video_memory >> 20, caps.direct_memory >> 20);
            let g: &'static Gpu = Box::leak(Box::new(Gpu {
                push: khr::push_descriptor::Device::new(&instance, &dev),
                swap: khr::swapchain::Device::new(&instance, &dev),
                trees: khr::acceleration_structure::Device::new(&instance, &dev),
                dynamic: ash::ext::extended_dynamic_state3::Device::new(&instance, &dev),
                conditional: ash::ext::conditional_rendering::Device::new(&instance, &dev),
                surface: khr::surface::Instance::new(&entry, &instance),
                debug_dev: debug.as_ref().map(|_| ash::ext::debug_utils::Device::new(&instance, &dev)),
                debug,
                memory: memory::Allocator::new(mem_props, f12.buffer_device_address != 0, caps.direct_memory),
                _entry: entry,
                instance,
                pdev,
                dev,
                queue: Mutex::new(queue),
                family,
                side,
                caps,
                table,
                layout,
                cache,
                queries,
                timeline,
                submitted: AtomicU64::new(0),
                finished: AtomicU64::new(0),
                garbage: Mutex::new(VecDeque::new()),
                free_commands: Mutex::new(Vec::new()),
                ready_commands: Mutex::new(Vec::new()),
                clean: (Mutex::new(false), Condvar::new()),
                fault,
            }));
            g.fill_nulls()?;
            if let Some(e) = extras {
                e.opened(&g.raw(), family);
            }
            std::thread::Builder::new().name("cleaner".into()).spawn(move || g.cleaner()).map_err(|e| e.to_string())?;
            Ok(g)
        }
    }

    /// The device as the vendors' libraries want it; for nothing else.
    pub fn raw(&self) -> Raw<'_> {
        Raw { instance: &self.instance, physical: self.pdev, device: &self.dev }
    }

    /// The pipeline cache, to keep for the next run.
    pub fn cache_data(&self) -> Vec<u8> {
        // SAFETY: the device's own cache.
        unsafe { self.dev.get_pipeline_cache_data(self.cache) }.unwrap_or_default()
    }

    /// The number the next submission gets.
    pub fn next_submission(&self) -> u64 {
        self.submitted.load(Acquire) + 1
    }

    pub fn finished(&self) -> u64 {
        // SAFETY: the device's own semaphore.
        let v = unsafe { self.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.finished.fetch_max(v, AcqRel).max(v)
    }

    /// Waits until the device has finished submission `n` (of either queue). False: it stopped answering.
    pub fn wait(&self, n: u64) -> bool {
        let (timeline, finished, n) = match &self.side {
            Some(s) if n & BESIDE != 0 => (s.timeline, &s.finished, n & !BESIDE),
            _ => (self.timeline, &self.finished, n & !BESIDE),
        };
        if finished.load(Acquire) >= n {
            return true;
        }
        let (s, v) = ([timeline], [n]);
        // SAFETY: the device's own semaphore.
        let r = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), 10_000_000_000) };
        if let Err(e) = r {
            gpu_log!(2, "waiting for submission {n} (finished {}): {e}", finished.load(Acquire));
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.lost();
            }
            return false;
        }
        finished.fetch_max(n, AcqRel);
        true
    }

    pub(crate) fn retire(&self, g: Garbage) {
        // (Recordings not submitted yet may name it: kept for a few submissions more.)
        let at = self.submitted.load(Acquire) + 8;
        self.garbage.lock().push_back((at, g));
    }

    /// Has what the device no longer uses freed. Called once a frame.
    pub fn collect(&self) {
        *self.clean.0.lock() = true;
        self.clean.1.notify_one();
    }

    /// The cleaner, a thread of its own: both freeing things and making a recording ready to be used again can take longer than
    /// the threads that draw have.
    fn cleaner(&'static self) {
        loop {
            {
                let mut g = self.clean.0.lock();
                while !std::mem::take(&mut *g) {
                    self.clean.1.wait(&mut g);
                }
            }
            self.make_ready();
            self.free_garbage();
        }
    }

    fn free_garbage(&self) {
        let done = self.finished();
        loop {
            let g = {
                let mut q = self.garbage.lock();
                match q.front() {
                    Some(x) if x.0 <= done => q.pop_front().unwrap().1,
                    _ => break,
                }
            };
            // SAFETY: no submission names these any more.
            unsafe {
                match g {
                    Garbage::Image(i, m) => {
                        self.dev.destroy_image(i, None);
                        self.memory.free(&self.dev, m);
                    }
                    Garbage::View(v, sampled, storage) => {
                        self.table.free(sampled, storage);
                        self.dev.destroy_image_view(v, None);
                    }
                    Garbage::Buffer(b, m, index, address) => {
                        self.fault.freed(address);
                        self.table.free_buffer(index);
                        self.dev.destroy_buffer(b, None);
                        self.memory.free(&self.dev, m);
                    }
                    Garbage::Texels(v, read, write) => {
                        self.table.free_texels(read, write);
                        self.dev.destroy_buffer_view(v, None);
                    }
                    Garbage::Pipeline(p, parts) => {
                        self.dev.destroy_pipeline(p, None);
                        drop(parts);
                    }
                    Garbage::Tree(t) => self.trees.destroy_acceleration_structure(t, None),
                    Garbage::Swapchain(s, sems) => {
                        self.swap.destroy_swapchain(s, None);
                        for s in sems {
                            self.dev.destroy_semaphore(s, None);
                        }
                    }
                }
            }
        }
    }

    /// Video memory this program has and what it may have, as the system says now (or `GPU_BUDGET_MIB`), in bytes.
    pub fn video_memory(&self) -> (u64, u64) {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let used = self.memory.video_used();
        let mut limit = self.caps.video_memory;
        if self.caps.budget {
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            // SAFETY: plain query.
            unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p) };
            let p = p.memory_properties;
            limit = (0..p.memory_heap_count as usize).filter(|&i| p.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|i| b.heap_budget[i]).max().unwrap_or(limit);
        }
        (used, limit.min(self.memory.most()))
    }

    /// Video memory in use by this layer and reserved from the device, in bytes.
    pub fn memory_used(&self) -> (u64, u64) {
        self.memory.used()
    }

    pub fn validating(&self) -> bool {
        self.debug.is_some()
    }
}
