#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
mod common;
use ash::{Entry, vk};
use common::*;
use gpu_substrate::vulkan::*;
use std::process::Command;

#[test]
#[ignore = "requires Vulkan and glslangValidator"]
fn rebind() {
    unsafe {
        let entry = Entry::load().unwrap();
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default(), None)
            .unwrap();
        let physical = instance.enumerate_physical_devices().unwrap()[0];
        let props = instance.get_physical_device_properties(physical);
        println!("{:?}", props.device_name_as_c_str().unwrap());
        let family = instance
            .get_physical_device_queue_family_properties(physical)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.]);
        let d = instance
            .create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&[queue_info]),
                None,
            )
            .unwrap();
        let queue = d.get_device_queue(family, 0);
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let fence = d.create_fence(&Default::default(), None).unwrap();
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let bindings = [0, 1].map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(storage)
                .descriptor_count(1)
                .stage_flags(compute)
        });
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let descriptors = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&[vk::DescriptorPoolSize::default()
                        .ty(storage)
                        .descriptor_count(4)]),
                None,
            )
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptors)
                    .set_layouts(&[set_layout; 2]),
            )
            .unwrap();
        let constants = vk::PushConstantRange::default()
            .stage_flags(compute)
            .size(4);
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[constants]),
                None,
            )
            .unwrap();
        let pipelines = ["-DADD", "-DCONSUMER"].map(|define| {
            let output = Command::new("glslangValidator")
                .args([
                    "-V",
                    define,
                    "tests/rebind.comp",
                    "--quiet",
                    "-o",
                    "/dev/stdout",
                ])
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
            let words = ash::util::read_spv(&mut std::io::Cursor::new(output.stdout)).unwrap();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(compute)
                .module(module)
                .name(c"main");
            let pipeline = prepare(
                &d,
                vk::PipelineCache::null(),
                &vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage),
            )
            .unwrap();
            d.destroy_shader_module(module, None);
            pipeline
        });
        let memory = instance.get_physical_device_memory_properties(physical);
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let info = vk::BufferCreateInfo::default()
            .size(BYTES as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        let banks: [[_; 3]; 2] = std::array::from_fn(|bank| {
            std::array::from_fn(|j| {
                let b = Buffer::allocate(&d, &info, |req| {
                    (0..memory.memory_type_count)
                        .find(|&i| {
                            req.memory_type_bits & (1 << i) != 0
                                && memory.memory_types[i as usize]
                                    .property_flags
                                    .contains(host)
                        })
                        .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                })
                .unwrap();
                let p = d
                    .map_memory(b.memory().unwrap(), 0, BYTES as u64, Default::default())
                    .unwrap()
                    .cast::<[f32; WORDS]>();
                p.write(if j == 0 { input(bank) } else { GUARD });
                (b, p)
            })
        });
        let mut expected = [[GUARD; 2]; 2];
        for (bank, start, n) in RUNS {
            d.reset_command_pool(pool, Default::default()).unwrap();
            d.reset_fences(&[fence]).unwrap();
            d.begin_command_buffer(cmd, &Default::default()).unwrap();
            let buffers = &banks[bank];
            let before = allocations();
            scope(&d, cmd, |batch| {
                for i in 0..2 {
                    let views = [i, i + 1].map(|j| {
                        buffers[j]
                            .0
                            .view(
                                (start * 4) as _,
                                (n * 4) as _,
                                props.limits.min_storage_buffer_offset_alignment,
                            )
                            .unwrap()
                    });
                    batch.dispatch(
                        &pipelines[i],
                        sets[i],
                        views,
                        &(n as u32).to_ne_bytes(),
                        [(n as u32).div_ceil(128), 1, 1],
                    )?;
                    let (stage, access) = if i == 0 {
                        (
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        )
                    } else {
                        (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ)
                    };
                    d.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        stage,
                        Default::default(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(access)],
                        &[],
                        &[],
                    );
                }
                batch.submit(queue, fence)
            })
            .unwrap();
            assert_eq!(allocations(), before);
            reference(&mut expected[bank], bank, start, n);
            for ((_, p), want) in buffers[1..].iter().zip(&expected[bank]) {
                assert_eq!(p.read().map(f32::to_bits), want.map(f32::to_bits));
            }
        }
        drop(banks);
        drop(pipelines);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(descriptors, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_device(None);
        instance.destroy_instance(None);
    }
}
