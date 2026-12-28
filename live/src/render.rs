//! GPU composition of the picture: frames are uploaded as textures and scaled in a shader.

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, wgpu};
use std::sync::{Arc, Mutex};

pub const TEX_IN: u32 = 0;
pub const TEX_OUT: u32 = 1;
pub const TEX_RAW: u32 = 2;
pub const TEX_DIFF: u32 = 3;
const MAX_ITEMS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Item {
    pub dst: [f32; 4],
    pub src: [f32; 4],
    pub clip: [f32; 4],
    pub params: [f32; 4],
    pub flags: [u32; 4],
}

pub struct Upload {
    pub slot: usize,
    pub width: u32,
    pub height: u32,
    pub data: Arc<Vec<u8>>,
}

#[derive(Default)]
pub struct Pending {
    pub uploads: Vec<Upload>,
    pub upload_ms: f32,
}

struct Tex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    view_buf: wgpu::Buffer,
    items_buf: wgpu::Buffer,
    textures: Vec<Tex>,
    bind: wgpu::BindGroup,
    srgb: bool,
    count: u32,
}

fn make_tex(device: &wgpu::Device, w: u32, h: u32) -> Tex {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lazarus frame"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    Tex {
        texture,
        view,
        size: (w, h),
    }
}

fn make_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view_buf: &wgpu::Buffer,
    items: &wgpu::Buffer,
    tex: &[Tex],
) -> wgpu::BindGroup {
    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: view_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: items.as_entire_binding(),
        },
    ];
    for (i, t) in tex.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: 2 + i as u32,
            resource: wgpu::BindingResource::TextureView(&t.view),
        });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lazarus view"),
        layout,
        entries: &entries,
    })
}

pub fn init(rs: &egui_wgpu::RenderState) {
    let device = &rs.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lazarus view"),
        source: wgpu::ShaderSource::Wgsl(include_str!("view.wgsl").into()),
    });
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];
    for i in 0..3 {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 2 + i,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lazarus view"),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lazarus view"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lazarus view"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: rs.target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let items_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (MAX_ITEMS * std::mem::size_of::<Item>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let textures: Vec<Tex> = (0..3).map(|_| make_tex(device, 1, 1)).collect();
    let bind = make_bind(device, &layout, &view_buf, &items_buf, &textures);
    rs.renderer.write().callback_resources.insert(Resources {
        pipeline,
        layout,
        view_buf,
        items_buf,
        textures,
        bind,
        srgb: rs.target_format.is_srgb(),
        count: 0,
    });
}

pub struct Callback {
    pub items: Vec<Item>,
    pub rect: eframe::egui::Rect,
    pub pending: Arc<Mutex<Pending>>,
}

impl egui_wgpu::CallbackTrait for Callback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut Resources = res.get_mut().unwrap();
        let mut p = self.pending.lock().unwrap();
        if !p.uploads.is_empty() {
            let t0 = std::time::Instant::now();
            let mut rebind = false;
            for u in p.uploads.drain(..) {
                let t = &mut r.textures[u.slot];
                if t.size != (u.width, u.height) {
                    *t = make_tex(device, u.width, u.height);
                    rebind = true;
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &t.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &u.data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(u.width * 4),
                        rows_per_image: Some(u.height),
                    },
                    wgpu::Extent3d {
                        width: u.width,
                        height: u.height,
                        depth_or_array_layers: 1,
                    },
                );
            }
            if rebind {
                r.bind = make_bind(device, &r.layout, &r.view_buf, &r.items_buf, &r.textures);
            }
            p.upload_ms = t0.elapsed().as_secs_f32() * 1000.0;
        }
        let info = eframe::egui::PaintCallbackInfo {
            viewport: self.rect,
            clip_rect: self.rect,
            pixels_per_point: screen.pixels_per_point,
            screen_size_px: screen.size_in_pixels,
        };
        let vp = info.viewport_in_pixels();
        let view = [
            vp.width_px as f32,
            vp.height_px as f32,
            vp.left_px as f32,
            vp.top_px as f32,
        ];
        queue.write_buffer(&r.view_buf, 0, bytemuck::cast_slice(&view));
        let n = self.items.len().min(MAX_ITEMS);
        let mut items = self.items[..n].to_vec();
        for it in &mut items {
            it.flags[3] = r.srgb as u32;
        }
        if n > 0 {
            queue.write_buffer(&r.items_buf, 0, bytemuck::cast_slice(&items));
        }
        r.count = n as u32;
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let r: &Resources = res.get().unwrap();
        if r.count == 0 {
            return;
        }
        pass.set_pipeline(&r.pipeline);
        pass.set_bind_group(0, &r.bind, &[]);
        pass.draw(0..6, 0..r.count);
    }
}
