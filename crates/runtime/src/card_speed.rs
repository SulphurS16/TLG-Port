//! How fast the graphics card is, for the first start's settings (`pc_auto`): from a short-lived device of its own, before the game's is made.
//!
//! (From another port, `crates/runtime/src/hwprobe.rs`, 2026-12-26.)

use ash::vk;

pub struct Card {
    pub name: String,
    pub vendor: u32,
    pub discrete: bool,
    /// MiB of its own memory.
    pub vram: u64,
    /// A step of work of the kind the game's frames are made of, in milliseconds.
    pub step_ms: Option<f32>,
}

/// The card the renderer would take (`gpu::Gpu::new`: a discrete one first, then the larger memory), and how fast it is.
pub fn look() -> Option<Card> {
    // SAFETY: plain questions to the driver, and work of our own on a device made for it and given back.
    unsafe {
        let entry = ash::Entry::load().ok()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).ok()?;
        let mut best: Option<(Card, vk::PhysicalDevice)> = None;
        for pd in instance.enumerate_physical_devices().unwrap_or_default() {
            let props = instance.get_physical_device_properties(pd);
            let mem = instance.get_physical_device_memory_properties(pd);
            let vram = mem.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size >> 20).max().unwrap_or(0);
            let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if props.device_type != vk::PhysicalDeviceType::CPU && best.as_ref().is_none_or(|(b, _)| (discrete, vram) > (b.discrete, b.vram)) {
                best = Some((Card { name, vendor: props.vendor_id, discrete, vram, step_ms: None }, pd));
            }
        }
        if let Some((c, pd)) = best.as_mut() {
            match measure(&instance, *pd) {
                Ok(ms) => c.step_ms = Some(ms),
                Err(e) => eprintln!("the card's speed isn't known: {e}"),
            }
        }
        instance.destroy_instance(None);
        best.map(|b| b.0)
    }
}

/// How long the card takes for a step of work of the kind the game's frames are made of (`card_speed.comp`), in milliseconds: the shortest of many, in small pieces, so that
/// other programs on the card and its waking up don't count. Takes about a third of a second.
///
/// # Safety
/// `pd` is one of the instance's.
unsafe fn measure(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<f32, String> {
    let e = |what: &'static str| move |r: vk::Result| format!("{what}: {r}");
    unsafe {
        let props = instance.get_physical_device_properties(pd);
        let family = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0)
            .ok_or("no queue that tells the time")? as u32;
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let features = vk::PhysicalDeviceFeatures::default();
        let dev = instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&features), None).map_err(e("device"))?;
        let r = steps(instance, &dev, pd, family, props.limits.timestamp_period);
        let _ = dev.device_wait_idle();
        // (What was made on it goes with it: the process does this once.)
        dev.destroy_device(None);
        r
    }
}

/// # Safety
/// As `measure`.
unsafe fn steps(instance: &ash::Instance, dev: &ash::Device, pd: vk::PhysicalDevice, family: u32, ns: f32) -> Result<f32, String> {
    let e = |what: &'static str| move |r: vk::Result| format!("{what}: {r}");
    unsafe {
        let memory = instance.get_physical_device_memory_properties(pd);
        let image = |w: u32, h: u32, f: vk::Format| -> Result<(vk::Image, vk::ImageView), String> {
            let i = dev
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(f)
                        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED),
                    None,
                )
                .map_err(e("image"))?;
            let q = dev.get_image_memory_requirements(i);
            let ty = (0..memory.memory_type_count)
                .find(|&t| q.memory_type_bits >> t & 1 != 0 && memory.memory_types[t as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .ok_or("no memory of the card's")?;
            let m = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(q.size).memory_type_index(ty), None).map_err(e("memory"))?;
            dev.bind_image_memory(i, m, 0).map_err(e("memory"))?;
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, level_count: 1, layer_count: 1, ..Default::default() };
            let v = dev.create_image_view(&vk::ImageViewCreateInfo::default().image(i).view_type(vk::ImageViewType::TYPE_2D).format(f).subresource_range(range), None).map_err(e("view"))?;
            Ok((i, v))
        };
        let (grain, grain_view) = image(1024, 1024, vk::Format::R8G8B8A8_UNORM)?;
        let (picture, picture_view) = image(1920, 1080, vk::Format::R16G16B16A16_SFLOAT)?;
        let sampler = dev.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR), None).map_err(e("sampler"))?;
        let kinds = [vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE];
        let binds: Vec<_> = kinds.iter().enumerate().map(|(i, &k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(k).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let sets = [dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(e("layout"))?];
        let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 }];
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None).map_err(e("layout"))?;
        let words: Vec<u32> = include_bytes!("card_speed.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(e("program"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|x| format!("pipeline: {}", x.1))?[0];
        let sizes = [vk::DescriptorPoolSize { ty: kinds[0], descriptor_count: 1 }, vk::DescriptorPoolSize { ty: kinds[1], descriptor_count: 2 }];
        let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(e("set"))?;
        let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets)).map_err(e("set"))?;
        let infos = [grain_view, picture_view, grain_view].map(|v| [vk::DescriptorImageInfo { sampler, image_view: v, image_layout: vk::ImageLayout::GENERAL }]);
        let writes: Vec<_> = infos.iter().enumerate().map(|(i, x)| vk::WriteDescriptorSet::default().dst_set(set[0]).dst_binding(i as u32).descriptor_type(kinds[i]).image_info(x)).collect();
        dev.update_descriptor_sets(&writes, &[]);
        const N: u32 = 4;
        let questions = dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(N + 1), None).map_err(e("questions"))?;
        let commands = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(e("commands"))?;
        let c = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1)).map_err(e("commands"))?;
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e("fence"))?;
        let queue = dev.get_device_queue(family, 0);
        let all = |from, to| vk::MemoryBarrier::default().src_access_mask(from).dst_access_mask(to);
        let (begun, mut best) = (std::time::Instant::now(), f32::MAX);
        for turn in 0u32.. {
            if turn >= 4 && begun.elapsed().as_millis() > 330 {
                break;
            }
            dev.begin_command_buffer(c[0], &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(e("commands"))?;
            dev.cmd_reset_query_pool(c[0], questions, 0, N + 1);
            dev.cmd_bind_pipeline(c[0], vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_bind_descriptor_sets(c[0], vk::PipelineBindPoint::COMPUTE, layout, 0, &set, &[]);
            let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
            let written = all(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            if turn == 0 {
                let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, level_count: 1, layer_count: 1, ..Default::default() };
                let to = [grain, picture].map(|i| vk::ImageMemoryBarrier::default().image(i).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).dst_access_mask(vk::AccessFlags::SHADER_WRITE).subresource_range(range));
                dev.cmd_pipeline_barrier(c[0], vk::PipelineStageFlags::TOP_OF_PIPE, compute, Default::default(), &[], &[], &to);
                dev.cmd_push_constants(c[0], layout, vk::ShaderStageFlags::COMPUTE, 0, &0u32.to_le_bytes());
                dev.cmd_dispatch(c[0], 128, 128, 1);
                dev.cmd_pipeline_barrier(c[0], compute, compute, Default::default(), &[written], &[], &[]);
            }
            dev.cmd_push_constants(c[0], layout, vk::ShaderStageFlags::COMPUTE, 0, &1u32.to_le_bytes());
            dev.cmd_write_timestamp(c[0], vk::PipelineStageFlags::BOTTOM_OF_PIPE, questions, 0);
            for i in 0..N {
                dev.cmd_dispatch(c[0], 240, 135, 1);
                dev.cmd_pipeline_barrier(c[0], compute, compute, Default::default(), &[written], &[], &[]);
                dev.cmd_write_timestamp(c[0], vk::PipelineStageFlags::BOTTOM_OF_PIPE, questions, i + 1);
            }
            dev.end_command_buffer(c[0]).map_err(e("commands"))?;
            dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&c)], fence).map_err(e("work"))?;
            dev.wait_for_fences(&[fence], true, 5_000_000_000).map_err(e("work"))?;
            dev.reset_fences(&[fence]).map_err(e("fence"))?;
            let mut at = [0u64; N as usize + 1];
            dev.get_query_pool_results(questions, 0, &mut at, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(e("questions"))?;
            for w in at.windows(2) {
                let ms = w[1].wrapping_sub(w[0]) as f32 * ns / 1e6;
                if ms > 0.0 {
                    best = best.min(ms);
                }
            }
        }
        // (The rest goes with the device; validation layers would have it given back one by one.)
        for v in [grain_view, picture_view] {
            dev.destroy_image_view(v, None);
        }
        dev.destroy_pipeline(pipeline, None);
        if best == f32::MAX { Err("the card's clock stands still".into()) } else { Ok(best) }
    }
}
