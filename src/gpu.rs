//! Thin helpers over wgpu.

use wgpu::*;

pub struct Gpu {
    pub adapter: Adapter,
    pub device: Device,
    pub queue: Queue,
}

impl Gpu {
    pub fn new(instance: &Instance, surface: Option<&Surface>) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        }))
        .map_err(|e| format!("no usable GPU: {e}"))?;
        let limits = Limits {
            max_texture_dimension_2d: adapter.limits().max_texture_dimension_2d,
            max_compute_workgroup_storage_size: adapter.limits().max_compute_workgroup_storage_size,
            ..Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("gas giant"),
            required_limits: limits,
            required_features: adapter.features() & Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .map_err(|e| format!("could not open the GPU: {e}"))?;
        log::info!("using {:?}", adapter.get_info());
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    pub fn shader(&self, label: &str, source: String) -> ShaderModule {
        self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: ShaderSource::Wgsl(source.into()),
        })
    }

    pub fn compute(&self, module: &ShaderModule, entry: &str) -> ComputePipeline {
        self.device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    pub fn fullscreen(
        &self,
        module: &ShaderModule,
        entry: &str,
        format: TextureFormat,
        blend: Option<BlendState>,
    ) -> RenderPipeline {
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(FragmentState {
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend,
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    pub fn bind(&self, layout: &BindGroupLayout, entries: &[(u32, BindingResource)]) -> BindGroup {
        let entries: Vec<_> = entries
            .iter()
            .map(|(binding, resource)| BindGroupEntry {
                binding: *binding,
                resource: resource.clone(),
            })
            .collect();
        self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    pub fn buffer(&self, label: &str, size: u64, usage: BufferUsages) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn buffer_with<T: bytemuck::Pod>(
        &self,
        label: &str,
        data: &[T],
        usage: BufferUsages,
    ) -> Buffer {
        let bytes = bytemuck::cast_slice(data);
        let buffer = self.buffer(label, bytes.len() as u64, usage);
        self.queue.write_buffer(&buffer, 0, bytes);
        buffer
    }

    pub fn texture(
        &self,
        label: &str,
        (width, height): (u32, u32),
        mips: u32,
        format: TextureFormat,
        usage: TextureUsages,
    ) -> Texture {
        self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    pub fn wait(&self) {
        if let Err(e) = self.device.poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            log::error!("waiting for the GPU failed: {e}");
        }
    }
}

pub fn mip_view(texture: &Texture, level: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}
