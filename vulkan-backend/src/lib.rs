//! LispLighter proof-of-concept: independent Vulkan FP32 matmul device.
//! Only explicitly selected Mesa-friendly hardware vendors; never software CPU or NVIDIA.
use ash::{vk, Device, Entry, Instance};
use std::mem::size_of;
use std::{
    cell::RefCell,
    ffi::{c_void, CStr},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::Mutex,
};
type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

thread_local! { static LAST: RefCell<String> = const { RefCell::new(String::new()) }; }
fn fail(e: String) -> i32 {
    LAST.with(|s| *s.borrow_mut() = e);
    -1
}
fn guarded(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => fail(e),
        Err(_) => fail("panic in Vulkan backend".into()),
    }
}
#[no_mangle]
pub unsafe extern "C" fn ll_vk_last_error(out: *mut u8, cap: usize) -> usize {
    LAST.with(|s| {
        let s = s.borrow();
        let b = s.as_bytes();
        if !out.is_null() && cap > 0 {
            let n = b.len().min(cap - 1);
            ptr::copy_nonoverlapping(b.as_ptr(), out, n);
            *out.add(n) = 0;
        }
        b.len()
    })
}

struct VkContext {
    _entry: Entry,
    instance: Instance,
    device: Option<Device>,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    family: u32,
    name: String,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    descriptors: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    tiled_pipeline: vk::Pipeline,
    pool: vk::CommandPool,
    prepared: Vec<Prepared>,
}
impl VkContext {
    fn dev(&self) -> &Device {
        self.device.as_ref().unwrap()
    }
    unsafe fn create() -> Result<Self> {
        let entry = Entry::load().map_err(err)?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"LispLighter")
            .api_version(vk::API_VERSION_1_1);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .map_err(err)?;
        let mut c = Self {
            _entry: entry,
            instance,
            device: None,
            physical: vk::PhysicalDevice::null(),
            queue: vk::Queue::null(),
            family: 0,
            name: String::new(),
            memory: Default::default(),
            limits: Default::default(),
            descriptors: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            tiled_pipeline: vk::Pipeline::null(),
            pool: vk::CommandPool::null(),
            prepared: Vec::new(),
        };
        let mut candidates = vec![];
        for physical in c.instance.enumerate_physical_devices().map_err(err)? {
            let p = c.instance.get_physical_device_properties(physical);
            // Broadcom, Intel, AMD; require a physical hardware GPU and a compute family.
            if !matches!(p.vendor_id, 0x14e4 | 0x8086 | 0x1002)
                || p.device_type == vk::PhysicalDeviceType::CPU
                || p.api_version < vk::API_VERSION_1_1
            {
                continue;
            }
            if let Some(family) = c
                .instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                candidates.push((
                    p.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU,
                    physical,
                    p,
                    family as u32,
                ));
            }
        }
        candidates.sort_by_key(|x| x.0);
        let (_, physical, p, family) = candidates
            .into_iter()
            .next()
            .ok_or("No supported hardware Vulkan compute device")?;
        c.physical = physical;
        c.family = family;
        c.name = CStr::from_ptr(p.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();
        c.memory = c.instance.get_physical_device_memory_properties(physical);
        c.limits = p.limits;
        let priority = [1.0];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priority)];
        c.device = Some(
            c.instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&queue_info),
                    None,
                )
                .map_err(err)?,
        );
        c.queue = c.dev().get_device_queue(family, 0);
        let bindings: Vec<_> = (0..4)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        c.descriptors = c
            .dev()
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(err)?;
        let layouts = [c.descriptors];
        c.layout = c
            .dev()
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
            .map_err(err)?;
        c.pipeline = c.make_pipeline(include_bytes!(concat!(env!("OUT_DIR"), "/matmul.spv")))?;
        c.tiled_pipeline = c.make_pipeline(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/matmul_tiled.spv"
        )))?;
        c.pool = c
            .dev()
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
            .map_err(err)?;
        Ok(c)
    }
    unsafe fn make_pipeline(&self, shader_data: &[u8]) -> Result<vk::Pipeline> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(shader_data)).map_err(err)?;
        let module = self
            .dev()
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(err)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout)];
        let pipelines = self
            .dev()
            .create_compute_pipelines(vk::PipelineCache::null(), &info, None);
        self.dev().destroy_shader_module(module, None);
        let pipeline = match pipelines {
            Ok(v) => v[0],
            Err((v, e)) => {
                for p in v {
                    if p != vk::Pipeline::null() {
                        self.dev().destroy_pipeline(p, None)
                    }
                }
                return Err(err(e));
            }
        };
        Ok(pipeline)
    }
    unsafe fn prepared_matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        shape: [u32; 3],
        tiled: bool,
    ) -> Result<()> {
        // Retain three recent shapes so alternating X*Wx and H*Uh can reuse
        // buffers + a recorded command. Bound cache payload to 64 MiB.
        let bytes = a
            .len()
            .checked_add(b.len())
            .and_then(|v| v.checked_add(out.len()))
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_add(12))
            .ok_or("workspace size overflow")?;
        let groups = [shape[2].div_ceil(8), shape[0].div_ceil(8)];
        if groups[0] > self.limits.max_compute_work_group_count[0]
            || groups[1] > self.limits.max_compute_work_group_count[1]
        {
            return Err("dispatch too large".into());
        }
        let ix = self
            .prepared
            .iter()
            .position(|p| p.shape == shape && p.tiled == tiled);
        let mut ws = if let Some(i) = ix {
            self.prepared.remove(i)
        } else {
            while !self.prepared.is_empty()
                && (self.prepared.len() >= 3
                    || self.prepared.iter().map(|p| p.bytes).sum::<usize>() + bytes
                        > 64 * 1024 * 1024)
            {
                self.prepared.remove(0);
            }
            Prepared::new(
                self,
                shape,
                tiled,
                [a.len() * 4, b.len() * 4, out.len() * 4, 12],
            )?
        };
        let res = ws.run(self.queue, a, b, out);
        if res.is_ok() && bytes <= 64 * 1024 * 1024 {
            self.prepared.push(ws);
        }
        res
    }
    unsafe fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let groups = [n.div_ceil(8), m.div_ceil(8)];
        if groups[0] > self.limits.max_compute_work_group_count[0]
            || groups[1] > self.limits.max_compute_work_group_count[1]
        {
            return Err("dispatch too large".into());
        }
        let dev = self.dev();
        let ab = Buffer::new(self, std::mem::size_of_val(a) as u64)?;
        let bb = Buffer::new(self, std::mem::size_of_val(b) as u64)?;
        let cb = Buffer::new(self, std::mem::size_of_val(out) as u64)?;
        let db = Buffer::new(self, 12)?;
        ab.write(a)?;
        bb.write(b)?;
        db.write(&[m, k, n])?;
        let mut call = Dispatch {
            dev: dev.clone(),
            pool: self.pool,
            desc_pool: vk::DescriptorPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
        };
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4,
        }];
        call.desc_pool = dev
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(err)?;
        let layouts = [self.descriptors];
        let set = dev
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(call.desc_pool)
                    .set_layouts(&layouts),
            )
            .map_err(err)?[0];
        let buffers = [ab.info(), bb.info(), cb.info(), db.info()];
        let writes: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, x)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(x))
            })
            .collect();
        dev.update_descriptor_sets(&writes, &[]);
        call.cmd = dev
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(err)?[0];
        dev.begin_command_buffer(
            call.cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(err)?;
        dev.cmd_bind_pipeline(call.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        dev.cmd_bind_descriptor_sets(
            call.cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[set],
            &[],
        );
        dev.cmd_dispatch(call.cmd, groups[0], groups[1], 1);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        dev.cmd_pipeline_barrier(
            call.cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &barrier,
            &[],
            &[],
        );
        dev.end_command_buffer(call.cmd).map_err(err)?;
        call.fence = dev
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(err)?;
        let cmds = [call.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        dev.queue_submit(self.queue, &submit, call.fence)
            .map_err(err)?;
        // Explicitly synchronous proof, not the future batched/device-resident API.
        dev.wait_for_fences(&[call.fence], true, u64::MAX)
            .map_err(err)?;
        cb.read(out)?;
        Ok(())
    }
}
impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            if let Some(d) = &self.device {
                let _ = d.device_wait_idle();
                self.prepared.clear();
                if self.tiled_pipeline != vk::Pipeline::null() {
                    d.destroy_pipeline(self.tiled_pipeline, None);
                }
                if self.pool != vk::CommandPool::null() {
                    d.destroy_command_pool(self.pool, None);
                }
                if self.pipeline != vk::Pipeline::null() {
                    d.destroy_pipeline(self.pipeline, None);
                }
                if self.layout != vk::PipelineLayout::null() {
                    d.destroy_pipeline_layout(self.layout, None);
                }
                if self.descriptors != vk::DescriptorSetLayout::null() {
                    d.destroy_descriptor_set_layout(self.descriptors, None);
                }
                d.destroy_device(None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
struct Buffer {
    dev: Device,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
}
impl Buffer {
    unsafe fn new(c: &VkContext, size: u64) -> Result<Self> {
        if size == 0 || size > c.limits.max_storage_buffer_range as u64 {
            return Err("invalid storage size".into());
        }
        let dev = c.dev();
        let buf = dev
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(err)?;
        let mut b = Self {
            dev: dev.clone(),
            buf,
            mem: vk::DeviceMemory::null(),
            size,
        };
        let req = dev.get_buffer_memory_requirements(buf);
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..c.memory.memory_type_count)
            .find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && c.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or("no coherent host-visible GPU memory")?;
        b.mem = dev
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
            .map_err(err)?;
        dev.bind_buffer_memory(buf, b.mem, 0).map_err(err)?;
        Ok(b)
    }
    fn info(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo {
            buffer: self.buf,
            offset: 0,
            range: self.size,
        }
    }
    unsafe fn write<T: Copy>(&self, s: &[T]) -> Result<()> {
        if std::mem::size_of_val(s) as u64 != self.size {
            return Err("buffer length mismatch".into());
        }
        let p = self
            .dev
            .map_memory(self.mem, 0, self.size, vk::MemoryMapFlags::empty())
            .map_err(err)?;
        ptr::copy_nonoverlapping(s.as_ptr().cast::<u8>(), p.cast::<u8>(), self.size as usize);
        self.dev.unmap_memory(self.mem);
        Ok(())
    }
    unsafe fn read<T: Copy>(&self, s: &mut [T]) -> Result<()> {
        if std::mem::size_of_val(s) as u64 != self.size {
            return Err("buffer length mismatch".into());
        }
        let p = self
            .dev
            .map_memory(self.mem, 0, self.size, vk::MemoryMapFlags::empty())
            .map_err(err)?;
        ptr::copy_nonoverlapping(
            p.cast::<u8>(),
            s.as_mut_ptr().cast::<u8>(),
            self.size as usize,
        );
        self.dev.unmap_memory(self.mem);
        Ok(())
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.dev.destroy_buffer(self.buf, None);
            if self.mem != vk::DeviceMemory::null() {
                self.dev.free_memory(self.mem, None)
            }
        }
    }
}
struct Dispatch {
    dev: Device,
    pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}
impl Drop for Dispatch {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            if self.fence != vk::Fence::null() {
                self.dev.destroy_fence(self.fence, None)
            }
            if self.cmd != vk::CommandBuffer::null() {
                self.dev.free_command_buffers(self.pool, &[self.cmd])
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                self.dev.destroy_descriptor_pool(self.desc_pool, None)
            }
        }
    }
}
// Persistently mapped, coherent host-visible allocation. The handle mutex
// serializes all CPU access and queue work; its mapping stays valid until Drop.
struct MappedBuffer {
    buffer: Buffer,
    mapped: *mut u8,
}
// Mapping is Vulkan device memory, valid across host threads until unmap;
// no concurrent reads/writes because all access is protected by Handle.
unsafe impl Send for MappedBuffer {}
impl MappedBuffer {
    unsafe fn new(c: &VkContext, size: usize) -> Result<Self> {
        let buffer = Buffer::new(c, size as u64)?;
        let mapped = buffer
            .dev
            .map_memory(buffer.mem, 0, buffer.size, vk::MemoryMapFlags::empty())
            .map_err(err)?
            .cast();
        Ok(Self { buffer, mapped })
    }
    unsafe fn write<T: Copy>(&mut self, s: &[T]) {
        assert_eq!(std::mem::size_of_val(s) as u64, self.buffer.size);
        ptr::copy_nonoverlapping(s.as_ptr().cast(), self.mapped, self.buffer.size as usize)
    }
    unsafe fn read<T: Copy>(&self, s: &mut [T]) {
        assert_eq!(std::mem::size_of_val(s) as u64, self.buffer.size);
        ptr::copy_nonoverlapping(
            self.mapped,
            s.as_mut_ptr().cast(),
            self.buffer.size as usize,
        )
    }
}
impl Drop for MappedBuffer {
    fn drop(&mut self) {
        unsafe { self.buffer.dev.unmap_memory(self.buffer.mem) }
    }
}
struct Prepared {
    // Dispatch first: drop waits for device idle before buffers are freed.
    dispatch: Dispatch,
    buffers: [MappedBuffer; 4],
    shape: [u32; 3],
    tiled: bool,
    bytes: usize,
}
impl Prepared {
    unsafe fn new(c: &VkContext, shape: [u32; 3], tiled: bool, sizes: [usize; 4]) -> Result<Self> {
        let d = c.dev();
        let mut buffers = [
            MappedBuffer::new(c, sizes[0])?,
            MappedBuffer::new(c, sizes[1])?,
            MappedBuffer::new(c, sizes[2])?,
            MappedBuffer::new(c, sizes[3])?,
        ];
        buffers[3].write(&shape);
        let mut dispatch = Dispatch {
            dev: d.clone(),
            pool: c.pool,
            desc_pool: vk::DescriptorPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
        };
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4,
        }];
        dispatch.desc_pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(err)?;
        let layouts = [c.descriptors];
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(dispatch.desc_pool)
                    .set_layouts(&layouts),
            )
            .map_err(err)?[0];
        let info = buffers.each_ref().map(|b| b.buffer.info());
        let writes: Vec<_> = info
            .iter()
            .enumerate()
            .map(|(i, x)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(x))
            })
            .collect();
        d.update_descriptor_sets(&writes, &[]);
        dispatch.cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(c.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(err)?[0];
        d.begin_command_buffer(dispatch.cmd, &vk::CommandBufferBeginInfo::default())
            .map_err(err)?;
        d.cmd_bind_pipeline(
            dispatch.cmd,
            vk::PipelineBindPoint::COMPUTE,
            if tiled { c.tiled_pipeline } else { c.pipeline },
        );
        d.cmd_bind_descriptor_sets(
            dispatch.cmd,
            vk::PipelineBindPoint::COMPUTE,
            c.layout,
            0,
            &[set],
            &[],
        );
        d.cmd_dispatch(dispatch.cmd, shape[2].div_ceil(8), shape[0].div_ceil(8), 1);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        d.cmd_pipeline_barrier(
            dispatch.cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &barrier,
            &[],
            &[],
        );
        d.end_command_buffer(dispatch.cmd).map_err(err)?;
        dispatch.fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(err)?;
        Ok(Self {
            dispatch,
            buffers,
            shape,
            tiled,
            bytes: sizes.iter().sum(),
        })
    }
    unsafe fn run(
        &mut self,
        queue: vk::Queue,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.buffers[0].write(a);
        self.buffers[1].write(b);
        let d = &self.dispatch.dev;
        d.reset_fences(&[self.dispatch.fence]).map_err(err)?;
        let cmds = [self.dispatch.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        d.queue_submit(queue, &submit, self.dispatch.fence)
            .map_err(err)?;
        d.wait_for_fences(&[self.dispatch.fence], true, u64::MAX)
            .map_err(err)?;
        self.buffers[2].read(out);
        Ok(())
    }
}
type Handle = Mutex<VkContext>;
#[no_mangle]
pub unsafe extern "C" fn ll_vk_create(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return fail("null context pointer".into());
    }
    *out = ptr::null_mut();
    guarded(|| {
        let c = VkContext::create()?;
        *out = Box::into_raw(Box::new(Mutex::new(c))).cast();
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn ll_vk_destroy(ctx: *mut c_void) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx.cast::<Handle>()));
    }
}
#[no_mangle]
pub unsafe extern "C" fn ll_vk_name(ctx: *mut c_void, out: *mut u8, cap: usize) -> i32 {
    guarded(|| {
        let c = ctx
            .cast::<Handle>()
            .as_ref()
            .ok_or("null context")?
            .lock()
            .map_err(err)?;
        if out.is_null() || cap <= c.name.len() {
            return Err("name buffer too small".into());
        }
        ptr::copy_nonoverlapping(c.name.as_ptr(), out, c.name.len());
        *out.add(c.name.len()) = 0;
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn ll_vk_matmul(
    ctx: *mut c_void,
    a: *const f32,
    a_len: usize,
    b: *const f32,
    b_len: usize,
    out: *mut f32,
    out_len: usize,
    m: u32,
    k: u32,
    n: u32,
) -> i32 {
    guarded(|| {
        let ctx = ctx.cast::<Handle>().as_ref().ok_or("null context")?;
        if a.is_null() || b.is_null() || out.is_null() || m == 0 || k == 0 || n == 0 {
            return Err("invalid matrix arguments".into());
        }
        let mul = |x: u32, y: u32| {
            (x as usize)
                .checked_mul(y as usize)
                .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
                .ok_or("matrix size overflow")
        };
        if a_len != mul(m, k)? || b_len != mul(k, n)? || out_len != mul(m, n)? {
            return Err("matrix length mismatch".into());
        }
        // Caller must pass distinct input/output regions of these lengths.
        ctx.lock().map_err(err)?.matmul(
            slice::from_raw_parts(a, a_len),
            slice::from_raw_parts(b, b_len),
            slice::from_raw_parts_mut(out, out_len),
            m,
            k,
            n,
        )
    })
}
#[no_mangle]
pub unsafe extern "C" fn ll_vk_matmul_prepared(
    ctx: *mut c_void,
    a: *const f32,
    a_len: usize,
    b: *const f32,
    b_len: usize,
    out: *mut f32,
    out_len: usize,
    m: u32,
    k: u32,
    n: u32,
    tiled: u32,
) -> i32 {
    guarded(|| {
        let ctx = ctx.cast::<Handle>().as_ref().ok_or("null context")?;
        if a.is_null() || b.is_null() || out.is_null() || m == 0 || k == 0 || n == 0 {
            return Err("invalid matmul arguments".into());
        }
        let count = |x: u32, y: u32| {
            (x as usize)
                .checked_mul(y as usize)
                .ok_or("dimension overflow")
        };
        if a_len != count(m, k)? || b_len != count(k, n)? || out_len != count(m, n)? {
            return Err("matrix length mismatch".into());
        }
        let cap = (isize::MAX as usize) / std::mem::size_of::<f32>();
        if a_len > cap || b_len > cap || out_len > cap {
            return Err("matrix byte size overflow".into());
        }
        ctx.lock().map_err(err)?.prepared_matmul(
            slice::from_raw_parts(a, a_len),
            slice::from_raw_parts(b, b_len),
            slice::from_raw_parts_mut(out, out_len),
            [m, k, n],
            tiled != 0,
        )
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_null_context() {
        unsafe {
            assert_ne!(ll_vk_create(ptr::null_mut()), 0);
            assert!(ll_vk_last_error(ptr::null_mut(), 0) > 0);
            assert_ne!(ll_vk_name(ptr::null_mut(), ptr::null_mut(), 0), 0);
            ll_vk_destroy(ptr::null_mut());
        }
    }

    #[test]
    #[ignore = "requires an Intel, AMD or Broadcom Vulkan compute device"]
    fn hardware_matmul() {
        struct Owned(*mut c_void);
        impl Drop for Owned {
            fn drop(&mut self) {
                unsafe { ll_vk_destroy(self.0) }
            }
        }

        unsafe {
            let mut raw = ptr::null_mut();
            assert_eq!(
                ll_vk_create(&mut raw),
                0,
                "{:?}",
                LAST.with(|s| s.borrow().clone())
            );
            let c = Owned(raw);
            let mut name = [0u8; 256];
            assert_eq!(ll_vk_name(c.0, name.as_mut_ptr(), name.len()), 0);
            println!("Hardware {:?}", CStr::from_ptr(name.as_ptr().cast()));
            for (m, k, n) in [
                (2, 3, 2),
                (11, 7, 13),
                (1, 9, 1),
                (9, 1, 3),
                (65, 19, 37),
                (128, 64, 16),
                (11, 7, 13),
            ] {
                let a: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 3.0) * 0.37).collect();
                let b: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 4.0) * 0.19).collect();
                let mut out = vec![f32::NAN; m * n];
                let status = ll_vk_matmul(
                    c.0,
                    a.as_ptr(),
                    a.len(),
                    b.as_ptr(),
                    b.len(),
                    out.as_mut_ptr(),
                    out.len(),
                    m as u32,
                    k as u32,
                    n as u32,
                );
                assert_eq!(status, 0, "{:?}", LAST.with(|s| s.borrow().clone()));
                // Both prepared variants must match the original scalar,
                // including partial workgroups, reuse, and cache eviction.
                for tiled in [0, 1] {
                    for change in [0.0f32, 0.5] {
                        let a2: Vec<f32> = a.iter().map(|x| *x + change).collect();
                        let mut prepared = vec![f32::NAN; m * n];
                        assert_eq!(
                            ll_vk_matmul_prepared(
                                c.0,
                                a2.as_ptr(),
                                a2.len(),
                                b.as_ptr(),
                                b.len(),
                                prepared.as_mut_ptr(),
                                prepared.len(),
                                m as u32,
                                k as u32,
                                n as u32,
                                tiled
                            ),
                            0,
                            "{:?}",
                            LAST.with(|s| s.borrow().clone())
                        );
                        for row in 0..m {
                            for col in 0..n {
                                let expected: f32 =
                                    (0..k).map(|j| a2[row * k + j] * b[j * n + col]).sum();
                                assert!(
                                    (prepared[row * n + col] - expected).abs()
                                        <= 4e-5 * expected.abs().max(1.0)
                                );
                                if change == 0.0 {
                                    assert!(
                                        (prepared[row * n + col] - out[row * n + col]).abs()
                                            <= 4e-5 * out[row * n + col].abs().max(1.0)
                                    )
                                }
                            }
                        }
                    }
                }
                for row in 0..m {
                    for col in 0..n {
                        let expected: f32 = (0..k).map(|i| a[row * k + i] * b[i * n + col]).sum();
                        assert!(
                            (out[row * n + col] - expected).abs() <= 2e-5 * expected.abs().max(1.0)
                        );
                    }
                }
                assert_ne!(
                    ll_vk_matmul(
                        c.0,
                        a.as_ptr(),
                        a.len() - 1,
                        b.as_ptr(),
                        b.len(),
                        out.as_mut_ptr(),
                        out.len(),
                        m as u32,
                        k as u32,
                        n as u32
                    ),
                    0
                );
                assert_ne!(
                    ll_vk_matmul(
                        c.0,
                        a.as_ptr(),
                        a.len(),
                        b.as_ptr(),
                        b.len(),
                        out.as_mut_ptr(),
                        out.len(),
                        0,
                        k as u32,
                        n as u32
                    ),
                    0
                );
            }
        }
    }
}
