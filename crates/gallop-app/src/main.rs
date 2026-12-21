//! `Gallop.app` — Refined native macOS Control Center for the Gallop
//! Inkling 2 Mini Metal 4 Inference Engine on Mac Studio M2 Max 64GB.
//!
//! Features:
//! - Balanced macOS frosted vibrancy (`WindowBackgroundAppearance::Blurred`) with
//!   high-contrast WCAG AA+ legibility over both light and dark wallpapers
//! - Seamless transparent macOS titlebar with integrated segmented switcher
//! - Rock-solid fixed geometry (zero height jump across tabs or toast notices)
//! - Real-time Metal Canvas throughput sparkline & true proportional 64GB UMA ribbon

mod ipc_client;
mod velocity_fx;

use gallop_protocol::{
    EngineConfig, EngineState, IpcRequest, IpcResponse, KvPrecision, ModelArchitecture,
    ReasoningEffort, TelemetrySnapshot,
};
use gpui::{
    canvas, div, hsla, img, linear_color_stop, linear_gradient, point, prelude::*, px, rgba, size,
    App, Application, Bounds, Context, FontWeight, Image, ImageFormat, ObjectFit, PathBuilder,
    Point, SharedString, TitlebarOptions, Window, WindowBackgroundAppearance, WindowBounds,
    WindowOptions,
};
use ipc_client::DaemonClient;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use velocity_fx::{VelocityFxState, VelocityRenderParams};

const APP_ICON_PNG: &[u8] = include_bytes!("../assets/AppIcon.png");
const LOGO_UI_PNG: &[u8] = include_bytes!("../assets/logo_ui.png");

const SPARKLINE_SAMPLES: usize = 36;
const WINDOW_WIDTH: f32 = 780.0;
const WINDOW_HEIGHT: f32 = 560.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Overview,
    Engine,
}

struct ToastNotice {
    message: String,
    is_error: bool,
    expires_at: Instant,
}

struct GallopControlCenter {
    client: DaemonClient,
    telemetry: Option<TelemetrySnapshot>,
    config: EngineConfig,
    daemon_online: bool,
    active_tab: ActiveTab,
    tok_history: VecDeque<f32>,
    toast: Option<ToastNotice>,
    logo_image: Arc<Image>,
    velocity_fx: VelocityFxState,
    preview_generating: bool,
    prefill_frame_scheduled: bool,
    model_dropdown_open: bool,
}

impl GallopControlCenter {
    fn new(cx: &mut Context<Self>) -> Self {
        let client = DaemonClient::new();
        let initial = client.poll_telemetry().ok();
        let daemon_online = initial.is_some();
        let config = initial
            .as_ref()
            .map(|t| t.config.clone())
            .unwrap_or_default();
        let preview_generating = std::env::var("GALLOP_PREVIEW_GENERATING")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let mut tok_history = VecDeque::with_capacity(SPARKLINE_SAMPLES);
        let seed_val = if preview_generating {
            58.4
        } else {
            initial.as_ref().map(|t| t.decode_tok_s).unwrap_or(0.0)
        };
        for i in 0..SPARKLINE_SAMPLES {
            let v = if preview_generating {
                let t = i as f32 / SPARKLINE_SAMPLES as f32;
                42.0 + 18.0 * (t * 4.5).sin().abs() + 4.0 * (t * 11.0).cos()
            } else {
                seed_val
            };
            tok_history.push_back(v);
        }

        // Adaptive telemetry polling over local Unix Domain Socket:
        // 5Hz (200ms) while actively generating for crisp live tok/s updates,
        // 2Hz (500ms) when idle/ready to keep background overhead near zero.
        let poll_client = client.clone();
        cx.spawn(async move |this, cx| {
            let mut fast_poll = false;
            loop {
                let interval = if fast_poll { 200 } else { 500 };
                cx.background_executor()
                    .timer(Duration::from_millis(interval))
                    .await;
                let res = poll_client.poll_telemetry();
                let updated = this.update(cx, |view, cx| {
                    match res {
                        Ok(snap) => {
                            view.daemon_online = true;
                            view.config = snap.config.clone();
                            fast_poll = snap.state == EngineState::Generating;
                            if !view.preview_generating {
                                if view.tok_history.len() >= SPARKLINE_SAMPLES {
                                    view.tok_history.pop_front();
                                }
                                view.tok_history.push_back(snap.decode_tok_s);
                            }
                            view.telemetry = Some(snap);
                        }
                        Err(_) => {
                            view.daemon_online = false;
                            fast_poll = false;
                            if !view.preview_generating {
                                if view.tok_history.len() >= SPARKLINE_SAMPLES {
                                    view.tok_history.pop_front();
                                }
                                view.tok_history.push_back(0.0);
                            }
                        }
                    }
                    if let Some(t) = &view.toast {
                        if Instant::now() >= t.expires_at {
                            view.toast = None;
                        }
                    }
                    cx.notify();
                });
                if updated.is_err() {
                    break;
                }
            }
        })
        .detach();

        Self {
            client,
            telemetry: initial,
            config,
            daemon_online,
            active_tab: ActiveTab::Overview,
            tok_history,
            toast: None,
            logo_image: Arc::new(Image::from_bytes(ImageFormat::Png, LOGO_UI_PNG.to_vec())),
            velocity_fx: VelocityFxState::new(),
            preview_generating,
            prefill_frame_scheduled: false,
            model_dropdown_open: false,
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>, is_error: bool, cx: &mut Context<Self>) {
        self.toast = Some(ToastNotice {
            message: msg.into(),
            is_error,
            expires_at: Instant::now() + Duration::from_secs(4),
        });
        cx.notify();
    }

    fn send_cmd(&mut self, req: IpcRequest, cx: &mut Context<Self>) {
        match self.client.send(&req) {
            Ok(IpcResponse::Ok { message }) => self.show_toast(message, false, cx),
            Ok(IpcResponse::PiSynced { path, .. }) => {
                self.show_toast(format!("Synced Pi Agent -> {}", path.display()), false, cx);
            }
            Ok(IpcResponse::ClaudeSynced { path, model_id, .. }) => {
                self.show_toast(
                    format!("Synced Claude Code ({model_id}) -> {}", path.display()),
                    false,
                    cx,
                );
            }
            Ok(IpcResponse::Telemetry(snap)) => {
                self.telemetry = Some(snap);
                self.daemon_online = true;
                cx.notify();
            }
            Ok(IpcResponse::Error { message }) => self.show_toast(message, true, cx),
            Err(e) => {
                self.daemon_online = false;
                self.show_toast(e, true, cx);
            }
        }
    }

    fn send_cmd_async(&mut self, req: IpcRequest, pending_msg: impl Into<String>, cx: &mut Context<Self>) {
        self.show_toast(pending_msg, false, cx);
        let client = self.client.clone();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.send(&req) })
                .await;
            let _ = this.update(cx, |view, cx| match res {
                Ok(IpcResponse::Ok { message }) => view.show_toast(message, false, cx),
                Ok(IpcResponse::PiSynced { path, .. }) => {
                    view.show_toast(format!("Synced Pi Agent -> {}", path.display()), false, cx);
                }
                Ok(IpcResponse::ClaudeSynced { path, model_id, .. }) => {
                    view.show_toast(
                        format!("Synced Claude Code ({model_id}) -> {}", path.display()),
                        false,
                        cx,
                    );
                }
                Ok(IpcResponse::Telemetry(snap)) => {
                    view.telemetry = Some(snap);
                    view.daemon_online = true;
                    cx.notify();
                }
                Ok(IpcResponse::Error { message }) => view.show_toast(message, true, cx),
                Err(e) => {
                    view.daemon_online = false;
                    view.show_toast(e, true, cx);
                }
            });
        })
        .detach();
    }

    fn apply_config(&mut self, cx: &mut Context<Self>) {
        let cfg = self.config.clone();
        self.send_cmd_async(IpcRequest::UpdateConfig { config: cfg }, "Applying engine configuration...", cx);
    }

    // =========================================================================
    // Frosted Glass Primitives (Tuned for High Contrast Over Any Wallpaper)
    // =========================================================================

    fn glass_card() -> gpui::Div {
        div()
            .rounded(px(15.0))
            // Calm smoked-glass surface: translucent enough to breathe with blur,
            // dense enough that every label stays razor-sharp over bright wallpapers.
            .bg(rgba(0x161922C8))
            .border_1()
            .border_color(rgba(0xFFFFFF1C))
    }

    fn render_segmented_tab(
        &self,
        id: &'static str,
        label: &'static str,
        tab: ActiveTab,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.active_tab == tab;
        div()
            .id(id)
            .px(px(15.0))
            .py(px(5.0))
            .rounded(px(7.5))
            .cursor_pointer()
            .text_size(px(12.5))
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .bg(if active {
                rgba(0xFFFFFF28)
            } else {
                rgba(0x00000000)
            })
            .text_color(if active {
                rgba(0xFFFFFFFF)
            } else {
                rgba(0xE2E8F0B8)
            })
            .hover(move |s| {
                if active {
                    s
                } else {
                    s.text_color(rgba(0xFFFFFFFF))
                }
            })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.active_tab = tab;
                this.model_dropdown_open = false;
                cx.notify();
            }))
            .child(label)
    }

    fn render_segment_option(
        id: &'static str,
        label: &'static str,
        active: bool,
        on_click: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px(px(11.0))
            .py(px(4.0))
            .rounded(px(6.0))
            .cursor_pointer()
            .text_size(px(12.0))
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .bg(if active {
                rgba(0xFFFFFF2E)
            } else {
                rgba(0x00000000)
            })
            .text_color(if active {
                rgba(0xFFFFFFFF)
            } else {
                rgba(0xCBD5E1BB)
            })
            .hover(move |s| {
                if active {
                    s
                } else {
                    s.text_color(rgba(0xFFFFFFFF))
                }
            })
            .active(|s| s.opacity(0.78))
            .on_click(cx.listener(move |this, _, w, cx| on_click(this, w, cx)))
            .child(label)
    }

    fn render_macos_toggle(
        id: &'static str,
        enabled: bool,
        on_toggle: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .w(px(38.0))
            .h(px(22.0))
            .p(px(2.0))
            .rounded(px(11.0))
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_end()
            .when(!enabled, |d| d.justify_start())
            .bg(if enabled {
                rgba(0x30D158FF)
            } else {
                rgba(0xFFFFFF2A)
            })
            .border_1()
            .border_color(if enabled {
                rgba(0x30D158FF)
            } else {
                rgba(0xFFFFFF20)
            })
            .active(|s| s.opacity(0.8))
            .on_click(cx.listener(move |this, _, w, cx| on_toggle(this, w, cx)))
            .child(
                div()
                    .w(px(16.0))
                    .h(px(16.0))
                    .rounded(px(8.0))
                    .bg(rgba(0xFFFFFFFF)),
            )
    }

    fn render_primary_pill(
        id: &'static str,
        label: &'static str,
        on_click: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px(px(15.0))
            .py(px(7.0))
            .rounded(px(999.0))
            .bg(rgba(0xF8FAFCFF))
            .hover(|s| s.bg(rgba(0xFFFFFFFF)))
            .active(|s| s.opacity(0.8))
            .cursor_pointer()
            .text_size(px(12.0))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(rgba(0x0B0D12FF))
            .on_click(cx.listener(move |this, _, w, cx| on_click(this, w, cx)))
            .child(label)
    }

    fn render_ghost_pill(
        id: &'static str,
        label: &'static str,
        destructive: bool,
        on_click: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px(px(13.0))
            .py(px(7.0))
            .rounded(px(999.0))
            .bg(rgba(0xFFFFFF16))
            .border_1()
            .border_color(rgba(0xFFFFFF20))
            .hover(move |s| {
                if destructive {
                    s.bg(rgba(0xFF453A33))
                        .border_color(rgba(0xFF453A70))
                        .text_color(rgba(0xFFA098FF))
                } else {
                    s.bg(rgba(0xFFFFFF24)).text_color(rgba(0xFFFFFFFF))
                }
            })
            .active(|s| s.opacity(0.78))
            .cursor_pointer()
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgba(0xF1F5F9EB))
            .on_click(cx.listener(move |this, _, w, cx| on_click(this, w, cx)))
            .child(label)
    }

    /// Silky Metal Canvas Sparkline rendering real-time `tok/s` telemetry,
    /// upgraded with a luminous cyan-emerald gradient & pulsing emitter beacon during generation.
    fn render_sparkline(&self, fx: VelocityRenderParams) -> impl IntoElement {
        let samples: Vec<f32> = self.tok_history.iter().copied().collect();
        let is_live = self.preview_generating
            || self
                .telemetry
                .as_ref()
                .is_some_and(|t| matches!(t.state, EngineState::Ready | EngineState::Generating));
        let fx_active = fx.is_visible();

        canvas(
            move |_, _, _| {},
            move |bounds, _, window, _| {
                let w: f32 = bounds.size.width.into();
                let h: f32 = bounds.size.height.into();
                if w <= 4.0 || h <= 4.0 || samples.len() < 2 {
                    return;
                }

                let ox: f32 = bounds.origin.x.into();
                let oy: f32 = bounds.origin.y.into();
                let max_v = samples
                    .iter()
                    .copied()
                    .fold(25.0f32, f32::max)
                    .max(10.0);

                // Subtle horizontal baseline
                let mut base_line = PathBuilder::stroke(px(1.0));
                base_line.move_to(point(px(ox), px(oy + h - 4.0)));
                base_line.line_to(point(px(ox + w), px(oy + h - 4.0)));
                if let Ok(p) = base_line.build() {
                    window.paint_path(
                        p,
                        if fx_active {
                            hsla(0.535, 0.80, 0.72, 0.14 + 0.10 * fx.energy)
                        } else {
                            rgba(0xFFFFFF1C).into()
                        },
                    );
                }

                let n = samples.len();
                let step = (w - 6.0) / (n - 1) as f32;
                let mut pts: Vec<Point<gpui::Pixels>> = Vec::with_capacity(n);
                for (i, &v) in samples.iter().enumerate() {
                    let norm = (v / max_v).clamp(0.0, 1.0);
                    let x = ox + i as f32 * step;
                    let y = oy + (h - 6.0) - norm * (h - 16.0);
                    pts.push(point(px(x), px(y)));
                }

                // Soft translucent area fill under curve
                let mut fill_pb = PathBuilder::fill();
                fill_pb.move_to(point(px(ox), px(oy + h - 4.0)));
                fill_pb.line_to(pts[0]);
                for i in 1..n {
                    let prev = pts[i - 1];
                    let curr = pts[i];
                    let px_prev: f32 = prev.x.into();
                    let py_prev: f32 = prev.y.into();
                    let px_curr: f32 = curr.x.into();
                    let py_curr: f32 = curr.y.into();
                    let mid = point(
                        px((px_prev + px_curr) * 0.5),
                        px((py_prev + py_curr) * 0.5),
                    );
                    fill_pb.curve_to(mid, prev);
                }
                fill_pb.line_to(pts[n - 1]);
                fill_pb.line_to(point(px(ox + w - 6.0), px(oy + h - 4.0)));
                fill_pb.close();
                if let Ok(p) = fill_pb.build() {
                    let top_stop = if fx_active {
                        hsla(0.525, 0.92, 0.64, 0.24 + 0.14 * fx.energy)
                    } else if is_live {
                        rgba(0x30D1583D).into()
                    } else {
                        rgba(0xFFFFFF1C).into()
                    };
                    let fill_grad = linear_gradient(
                        180.0,
                        linear_color_stop(top_stop, 0.0),
                        linear_color_stop(rgba(0x00000000), 1.0),
                    );
                    window.paint_path(p, fill_grad);
                }

                // Crisp luminous stroke line (shifts smoothly to electric cyan-mint during generation)
                let mut stroke_pb = PathBuilder::stroke(px(if fx_active { 2.2 } else { 2.0 }));
                stroke_pb.move_to(pts[0]);
                for i in 1..n {
                    let prev = pts[i - 1];
                    let curr = pts[i];
                    let px_prev: f32 = prev.x.into();
                    let py_prev: f32 = prev.y.into();
                    let px_curr: f32 = curr.x.into();
                    let py_curr: f32 = curr.y.into();
                    let mid = point(
                        px((px_prev + px_curr) * 0.5),
                        px((py_prev + py_curr) * 0.5),
                    );
                    stroke_pb.curve_to(mid, prev);
                }
                stroke_pb.line_to(pts[n - 1]);
                if let Ok(p) = stroke_pb.build() {
                    if fx_active {
                        let line_grad = linear_gradient(
                            90.0,
                            linear_color_stop(hsla(0.455, 0.85, 0.62, 0.92), 0.0),
                            linear_color_stop(hsla(0.540, 0.98, 0.76, 1.0), 1.0),
                        );
                        window.paint_path(p, line_grad);
                    } else {
                        window.paint_path(
                            p,
                            if is_live {
                                rgba(0x34D399FF)
                            } else {
                                rgba(0xCBD5E199)
                            },
                        );
                    }
                }

                // Pulsing luminous emitter beacon at the live right-most frontier
                if fx_active {
                    let tip = pts[n - 1];
                    let tip_x: f32 = tip.x.into();
                    let tip_y: f32 = tip.y.into();
                    velocity_fx::paint_sparkline_emitter(window, tip_x, tip_y, fx);
                }
            },
        )
        .w(px(230.0))
        .h(px(74.0))
    }

    // =========================================================================
    // View 1: Minimalist Overview Stage (Fits Comfortably Inside 452px)
    // =========================================================================

    fn render_overview(
        &self,
        fx: VelocityRenderParams,
        is_generating: bool,
        is_prefilling: bool,
    ) -> impl IntoElement {
        let snap = self.telemetry.as_ref();

        let (hero_kicker, hero_num, live_badge) = if self.preview_generating {
            ("DECODE THROUGHPUT", "58.4".to_string(), Some("STREAMING"))
        } else if is_generating && is_prefilling && snap.map(|s| s.prefill_tok_s > 10.0).unwrap_or(false) {
            let pf = snap.map(|s| s.prefill_tok_s).unwrap_or(0.0);
            ("PREFILL THROUGHPUT", format!("{pf:.0}"), Some("PREFILL WARP"))
        } else {
            let dec = snap
                .map(|s| format!("{:.1}", s.decode_tok_s))
                .unwrap_or_else(|| "0.0".into());
            let badge = if is_generating {
                if is_prefilling {
                    Some("PREFILL WARP")
                } else {
                    Some("STREAMING")
                }
            } else {
                None
            };
            ("DECODE THROUGHPUT", dec, badge)
        };
        let hero_sub = snap
            .map(|s| {
                format!(
                    "Prefill {:.0} tok/s  ·  TTFT {:.0} ms  ·  {} reqs served",
                    s.prefill_tok_s, s.last_ttft_ms, s.total_requests_served
                )
            })
            .unwrap_or_else(|| "Idle · Ready for Claude Code & Pi Agent".into());

        let bw_pct = snap
            .map(|s| format!("{:.1}%", s.bandwidth_util_pct))
            .unwrap_or_else(|| "0.0%".into());
        let bw_sub = snap
            .map(|s| {
                format!(
                    "{:.1} / {:.0} GB/s",
                    s.effective_bandwidth_gbs, s.bandwidth_ceiling_gbs
                )
            })
            .unwrap_or_else(|| "0.0 / 400 GB/s".into());

        let radix_val = snap
            .map(|s| format!("{:.0}%", s.radix.hit_rate_pct))
            .unwrap_or_else(|| "0%".into());
        let radix_sub = snap
            .map(|s| format!("{} tok cached", s.radix.cached_tokens))
            .unwrap_or_else(|| "Prefix KV + Conv".into());

        let is_qwen4 = snap
            .and_then(|s| s.active_architecture)
            .map(|a| a == ModelArchitecture::Qwen4Moe)
            .unwrap_or(false);
        let is_glimmer = snap
            .and_then(|s| s.active_architecture)
            .map(|a| a == ModelArchitecture::MuseGlimmer15)
            .unwrap_or(false);
        let ple_mib = snap.map(|s| s.memory.ple_mmap_mib).unwrap_or(0) as f32;

        let (cell3_label, cell3_val, cell3_sub) = if is_qwen4 {
            (
                "HYBRID ENGINE",
                "QSA + DeltaNet".to_string(),
                format!("MMap PLE {:.1} GB (SSD)", ple_mib / 1024.0),
            )
        } else if is_glimmer {
            let df_val = snap
                .map(|s| {
                    if !s.dspark.enabled {
                        "Off".into()
                    } else if s.dspark.loaded {
                        if s.dspark.speedup_multiplier > 1.05 {
                            format!("{:.2}×", s.dspark.speedup_multiplier)
                        } else {
                            "Active".into()
                        }
                    } else {
                        "Dense INT4".into()
                    }
                })
                .unwrap_or_else(|| "Dense INT4".into());
            let df_sub = snap
                .map(|s| {
                    if s.dspark.loaded {
                        if s.dspark.total_draft_steps > 0 {
                            format!(
                                "dflash2 · {:.1} acc/step · {:.0} MB",
                                s.dspark.avg_accepted_tokens, s.memory.dspark_mib
                            )
                        } else {
                            format!("dflash2 · {:.0} MB", s.memory.dspark_mib)
                        }
                    } else {
                        "SWA-2048 + Global NoPE".into()
                    }
                })
                .unwrap_or_else(|| "SWA-2048 + Global NoPE".into());
            ("DFLASH-2 SPECULATOR", df_val, df_sub)
        } else {
            let dspark_val = snap
                .map(|s| {
                    if !s.dspark.enabled {
                        "Off".into()
                    } else if s.dspark.loaded {
                        if s.dspark.speedup_multiplier > 1.05 {
                            format!("{:.2}×", s.dspark.speedup_multiplier)
                        } else {
                            "Loaded".into()
                        }
                    } else {
                        "Armed".into()
                    }
                })
                .unwrap_or_else(|| "Armed".into());
            let dspark_sub = snap
                .map(|s| {
                    if s.dspark.loaded {
                        format!("mtp · {:.0} MB", s.memory.dspark_mib)
                    } else {
                        "mtp.safetensors".into()
                    }
                })
                .unwrap_or_else(|| "mtp.safetensors".into());
            ("DSPARK SPECULATOR", dspark_val, dspark_sub)
        };

        // Real proportional 64GB UMA computation
        let total_mib = snap
            .map(|s| s.memory.total_system_mib.max(1))
            .unwrap_or(65_536) as f32;
        let w_mib = snap.map(|s| s.memory.weights_mib).unwrap_or(0) as f32;
        let d_mib = snap.map(|s| s.memory.dspark_mib).unwrap_or(0) as f32;
        let kv_mib = snap
            .map(|s| s.memory.kv_cache_mib + s.memory.radix_prefix_mib + s.memory.scratch_arena_mib)
            .unwrap_or(0) as f32;
        let used_gb = (w_mib + d_mib + kv_mib) / 1024.0;
        let total_gb = total_mib / 1024.0;
        let free_gb = (total_gb - used_gb).max(0.0);

        let bar_total_px = 688.0f32;
        let w_px = (w_mib / total_mib * bar_total_px).clamp(0.0, bar_total_px);
        let d_px = (d_mib / total_mib * bar_total_px).clamp(0.0, bar_total_px - w_px);
        let kv_px = (kv_mib / total_mib * bar_total_px).clamp(0.0, bar_total_px - w_px - d_px);
        let legend_mid = if is_qwen4 {
            format!("PLE MMap {:.1} GB (SSD)", ple_mib / 1024.0)
        } else {
            format!("DSpark {:.2} GB", d_mib / 1024.0)
        };
        let legend_kv = if is_qwen4 {
            format!("QSA KV & DeltaNet {:.1} GB", kv_mib / 1024.0)
        } else {
            format!("KV & Radix {:.1} GB", kv_mib / 1024.0)
        };

        div()
            .flex()
            .flex_col()
            .size_full()
            .justify_between()
            .gap(px(14.0))
            // 1. Hero Throughput + Slipstream Velocity FX + Live Metal Sparkline
            .child(
                Self::glass_card()
                    .relative()
                    .overflow_hidden()
                    .when(fx.is_visible(), |d| {
                        d.border_color(hsla(
                            0.535 + 0.015 * fx.prefill_warp,
                            0.88,
                            0.72,
                            0.12 + 0.30 * fx.energy,
                        ))
                    })
                    .px(px(24.0))
                    .py(px(22.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    // Background GPU Slipstream Particles + Anamorphic Flares + Border Beams
                    .when(fx.is_visible(), |card| {
                        card.child(
                            canvas(
                                move |_, _, _| {},
                                move |bounds, _, window, _| {
                                    velocity_fx::paint_velocity_backdrop(window, bounds, fx);
                                },
                            )
                            .absolute()
                            .inset_0(),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if fx.is_visible() {
                                                hsla(0.535, 0.72, 0.86, 0.90)
                                            } else {
                                                rgba(0xCBD5E1BF).into()
                                            })
                                            .child(hero_kicker),
                                    )
                                    .when_some(live_badge, |row, badge_txt| {
                                        let pulse = 0.68 + 0.32 * (fx.pulse_t * 6.0).sin();
                                        row.child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(5.0))
                                                .px(px(7.0))
                                                .py(px(1.5))
                                                .rounded(px(999.0))
                                                .bg(hsla(0.535, 0.92, 0.62, 0.16 * fx.energy))
                                                .border_1()
                                                .border_color(hsla(
                                                    0.535,
                                                    0.92,
                                                    0.74,
                                                    0.36 * fx.energy,
                                                ))
                                                .child(
                                                    div()
                                                        .w(px(5.0))
                                                        .h(px(5.0))
                                                        .rounded(px(2.5))
                                                        .bg(hsla(
                                                            0.535,
                                                            0.98,
                                                            0.78,
                                                            pulse * fx.energy,
                                                        )),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(9.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(hsla(
                                                            0.535,
                                                            0.85,
                                                            0.88,
                                                            0.95 * fx.energy,
                                                        ))
                                                        .child(badge_txt),
                                                ),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_baseline()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(46.0))
                                            .line_height(px(48.0))
                                            .font_weight(FontWeight::LIGHT)
                                            .text_color(rgba(0xFFFFFFFF))
                                            .child(hero_num),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(15.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if fx.is_visible() {
                                                hsla(0.535, 0.78, 0.86, 0.92)
                                            } else {
                                                rgba(0xE2E8F0CC).into()
                                            })
                                            .child("tok/s"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgba(0xCBD5E1D9))
                                    .child(hero_sub),
                            ),
                    )
                    .child(self.render_sparkline(fx)),
            )
            // 2. Unified 3-Column Quiet Metric Strip (hairline vertical dividers)
            .child(
                Self::glass_card()
                    .py(px(18.0))
                    .flex()
                    .items_center()
                    .child(Self::render_stat_cell("MEMORY BANDWIDTH", bw_pct, bw_sub, false))
                    .child(Self::render_stat_cell("RADIX PREFIX CACHE", radix_val, radix_sub, true))
                    .child(Self::render_stat_cell(cell3_label, cell3_val, cell3_sub, true)),
            )
            // 3. Sculpted Proportional 64GB Unified Memory Ribbon
            .child(
                Self::glass_card()
                    .px(px(22.0))
                    .py(px(18.0))
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(13.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgba(0xFFFFFFFF))
                                    .child("Unified Memory"),
                            )
                            .child(
                                div()
                                    .font_family(SharedString::from("SF Mono"))
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgba(0xE2E8F0DD))
                                    .child(format!("{used_gb:.1} / {total_gb:.0} GB")),
                            ),
                    )
                    // 7px sculpted pill bar
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .h(px(7.0))
                            .rounded(px(3.5))
                            .overflow_hidden()
                            .bg(rgba(0xFFFFFF1A))
                            .when(w_px > 0.5, |d| {
                                d.child(div().w(px(w_px)).h_full().bg(rgba(0xF1F5F9F2)))
                            })
                            .when(d_px > 0.5, |d| {
                                d.child(div().w(px(d_px)).h_full().bg(rgba(0x34D399FF)))
                            })
                            .when(kv_px > 0.5, |d| {
                                d.child(div().w(px(kv_px)).h_full().bg(rgba(0x60A5FAFF)))
                            }),
                    )
                    // Crisp inline dot legend
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.5))
                            .text_color(rgba(0xCBD5E1CC))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(16.0))
                                    .child(Self::legend_dot(
                                        0xF1F5F9F2,
                                        format!("Weights {:.1} GB", w_mib / 1024.0),
                                    ))
                                    .child(Self::legend_dot(
                                        0x34D399FF,
                                        legend_mid,
                                    ))
                                    .child(Self::legend_dot(
                                        0x60A5FAFF,
                                        legend_kv,
                                    )),
                            )
                            .child(format!("{free_gb:.1} GB Free")),
                    ),
            )
    }

    fn render_stat_cell(
        label: &'static str,
        value: String,
        sub: String,
        with_left_divider: bool,
    ) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .flex_1()
            .px(px(22.0))
            .gap(px(5.0))
            .when(with_left_divider, |d| {
                d.border_l_1().border_color(rgba(0xFFFFFF18))
            })
            .child(
                div()
                    .text_size(px(10.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgba(0xCBD5E1B8))
                    .child(label),
            )
            .child(
                div()
                    .text_size(px(23.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgba(0xFFFFFFFF))
                    .child(value),
            )
            .child(
                div()
                    .text_size(px(11.5))
                    .text_color(rgba(0xCBD5E1CC))
                    .child(sub),
            )
    }

    fn legend_dot(color_rgba: u32, text: String) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .child(
                div()
                    .w(px(6.0))
                    .h(px(6.0))
                    .rounded(px(3.0))
                    .bg(rgba(color_rgba)),
            )
            .child(text)
    }

    // =========================================================================
    // View 2: Apple System Settings-Style Engine Tuning (Exact Same Stage Height!)
    // =========================================================================

    fn render_setting_row(
        title: &'static str,
        subtitle: &'static str,
        with_top_border: bool,
        control: impl IntoElement,
    ) -> impl IntoElement {
        div()
            .px(px(20.0))
            .h(px(56.0))
            .flex()
            .items_center()
            .justify_between()
            .when(with_top_border, |d| {
                d.border_t_1().border_color(rgba(0xFFFFFF14))
            })
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgba(0xFFFFFFFF))
                            .child(title),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(rgba(0xCBD5E1BB))
                            .child(subtitle),
                    ),
            )
            .child(control)
    }

    fn render_engine_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let cur_ctx = self.config.max_context_tokens;
        let cur_kv = self.config.kv_precision;
        let cur_dspark = self.config.enable_dspark;
        let cur_radix = self.config.enable_radix_cache;
        let cur_effort = self.config.default_reasoning_effort;
        let model_dir_str = self.config.model_dir.display().to_string();

        let seg_box = || {
            div()
                .flex()
                .items_center()
                .p(px(2.5))
                .gap(px(2.0))
                .rounded(px(8.0))
                .bg(rgba(0x090B1090))
                .border_1()
                .border_color(rgba(0xFFFFFF18))
        };

        div()
            .flex()
            .flex_col()
            .size_full()
            .justify_between()
            .gap(px(14.0))
            // Grouped Settings Inset List (5 * 56px = 280px)
            .child(
                Self::glass_card()
                    .flex()
                    .flex_col()
                    .child(Self::render_setting_row(
                        "Context Window",
                        "5:1 SWA/Global Hybrid KV allocation",
                        false,
                        seg_box()
                            .child(Self::render_segment_option("c32", "32K", cur_ctx == 32_768, |t, _, cx| {
                                t.config.max_context_tokens = 32_768;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("c128", "128K", cur_ctx == 131_072, |t, _, cx| {
                                t.config.max_context_tokens = 131_072;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("c256", "256K", cur_ctx == 262_144, |t, _, cx| {
                                t.config.max_context_tokens = 262_144;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("c512", "512K", cur_ctx == 524_288, |t, _, cx| {
                                t.config.max_context_tokens = 524_288;
                                t.apply_config(cx);
                            }, cx)),
                    ))
                    .child(Self::render_setting_row(
                        "KV Cache Precision",
                        "Global full-attention layers (32 vs 16 KiB/tok)",
                        true,
                        seg_box()
                            .child(Self::render_segment_option("kv16", "FP16", cur_kv == KvPrecision::Fp16, |t, _, cx| {
                                t.config.kv_precision = KvPrecision::Fp16;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("kv8", "Q8_0", cur_kv == KvPrecision::Q8_0, |t, _, cx| {
                                t.config.kv_precision = KvPrecision::Q8_0;
                                t.apply_config(cx);
                            }, cx)),
                    ))
                    .child(Self::render_setting_row(
                        "Default Thinking Effort",
                        "Inkling 2 Mini reasoning depth for Pi Agent",
                        true,
                        seg_box()
                            .child(Self::render_segment_option("ef-low", "Low", cur_effort == ReasoningEffort::Low, |t, _, cx| {
                                t.config.default_reasoning_effort = ReasoningEffort::Low;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("ef-med", "Med", cur_effort == ReasoningEffort::Medium, |t, _, cx| {
                                t.config.default_reasoning_effort = ReasoningEffort::Medium;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("ef-high", "High", cur_effort == ReasoningEffort::High, |t, _, cx| {
                                t.config.default_reasoning_effort = ReasoningEffort::High;
                                t.apply_config(cx);
                            }, cx))
                            .child(Self::render_segment_option("ef-xh", "XHigh", cur_effort == ReasoningEffort::XHigh, |t, _, cx| {
                                t.config.default_reasoning_effort = ReasoningEffort::XHigh;
                                t.apply_config(cx);
                            }, cx)),
                    ))
                    .child(Self::render_setting_row(
                        "DSpark Speculator",
                        "Native semi-autoregressive draft head (mtp.safetensors)",
                        true,
                        Self::render_macos_toggle("sw-dspark", cur_dspark, |t, _, cx| {
                            t.config.enable_dspark = !t.config.enable_dspark;
                            t.apply_config(cx);
                        }, cx),
                    ))
                    .child(Self::render_setting_row(
                        "Radix Prefix Cache",
                        "Preserve KV & short-conv checkpoints across Pi tool loops",
                        true,
                        Self::render_macos_toggle("sw-radix", cur_radix, |t, _, cx| {
                            t.config.enable_radix_cache = !t.config.enable_radix_cache;
                            t.apply_config(cx);
                        }, cx),
                    )),
            )
            // Compact Multi-Model Dropdown Switcher & Daemon Card (~72px)
            .child({
                let models = self
                    .telemetry
                    .as_ref()
                    .map(|t| t.available_models.clone())
                    .unwrap_or_default();
                let active_id = self
                    .telemetry
                    .as_ref()
                    .map(|t| t.active_model_id.clone())
                    .unwrap_or_default();
                let active_name_fallback = self
                    .telemetry
                    .as_ref()
                    .map(|t| t.active_model_name.clone())
                    .unwrap_or_default();
                let active_model = models.iter().find(|m| m.is_active || m.id == active_id);
                let active_label = active_model
                    .map(|m| m.display_name.clone())
                    .or_else(|| (!active_name_fallback.is_empty()).then_some(active_name_fallback))
                    .unwrap_or_else(|| model_dir_str.clone());
                let has_models = !models.is_empty();
                let is_open = self.model_dropdown_open && has_models;
                let dot_online = self.daemon_online && active_model.is_some();

                let dropdown_trigger = div()
                    .id("model-dropdown-trigger")
                    .w(px(320.0))
                    .h(px(30.0))
                    .px(px(11.0))
                    .rounded(px(8.0))
                    .bg(rgba(0x090B10B8))
                    .border_1()
                    .border_color(if is_open {
                        rgba(0x38BDF8AA)
                    } else {
                        rgba(0xFFFFFF22)
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .when(has_models, |el| {
                        el.cursor_pointer()
                            .hover(|s| s.border_color(rgba(0xFFFFFF38)).bg(rgba(0x0F131DD8)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.model_dropdown_open = !this.model_dropdown_open;
                                cx.notify();
                            }))
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .min_w_0()
                            .flex_1()
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .flex_shrink_0()
                                    .rounded(px(3.0))
                                    .bg(if dot_online {
                                        rgba(0x30D158FF)
                                    } else {
                                        rgba(0x64748BFF)
                                    }),
                            )
                            .child(
                                div()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgba(0xFFFFFFFF))
                                    .child(active_label),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .text_size(px(11.0))
                            .text_color(rgba(0xCBD5E1CC))
                            .child(if is_open { "▴" } else { "▾" }),
                    );

                Self::glass_card()
                    .px(px(20.0))
                    .h(px(72.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .min_w_0()
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgba(0xCBD5E1B8))
                                    .child("LOCAL MODEL (EXCLUSIVE HOT-SWAP)"),
                            )
                            .child(dropdown_trigger),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_shrink_0()
                            .items_center()
                            .gap(px(8.0))
                            .child(Self::render_ghost_pill(
                                "btn-reload",
                                "Reload",
                                false,
                                |this, _, cx| {
                                    let dir = this.config.model_dir.clone();
                                    this.send_cmd_async(
                                        IpcRequest::LoadModel { model_dir: dir },
                                        "Reloading local weights...",
                                        cx,
                                    );
                                },
                                cx,
                            ))
                            .child(Self::render_ghost_pill(
                                "btn-stop-daemon",
                                "Stop Daemon",
                                true,
                                |this, _, cx| this.send_cmd(IpcRequest::Shutdown, cx),
                                cx,
                            )),
                    )
            })
    }
}

impl Render for GallopControlCenter {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let snap = self.telemetry.as_ref();
        let state = if self.preview_generating {
            Some(EngineState::Generating)
        } else {
            snap.map(|s| s.state)
        };
        let is_generating = self.preview_generating
            || (self.daemon_online && state == Some(EngineState::Generating));
        let is_prefilling = !self.preview_generating
            && snap
                .map(|s| s.status_message.to_ascii_lowercase().contains("prefill"))
                .unwrap_or(false);
        let decode_tok_s = if self.preview_generating {
            58.4
        } else {
            snap.map(|s| s.decode_tok_s).unwrap_or(0.0)
        };
        let prefill_tok_s = if self.preview_generating {
            1042.0
        } else {
            snap.map(|s| s.prefill_tok_s).unwrap_or(0.0)
        };

        let (fx, needs_next_frame) =
            self.velocity_fx
                .tick(is_generating, is_prefilling, decode_tok_s, prefill_tok_s);
        if needs_next_frame && self.active_tab == ActiveTab::Overview {
            if is_prefilling {
                // During heavy compute-bound Prefill, pace WindowServer frosted-blur redraws to ~30 FPS
                // so gallopd retains maximum M2 Max Tensor Core throughput for Claude Code cold TTFT!
                if !self.prefill_frame_scheduled {
                    self.prefill_frame_scheduled = true;
                    cx.spawn(async move |this, cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(33))
                            .await;
                        let _ = this.update(cx, |view, cx| {
                            view.prefill_frame_scheduled = false;
                            cx.notify();
                        });
                    })
                    .detach();
                }
            } else {
                window.request_animation_frame();
            }
        }

        let (status_label, dot_color, halo_color) = match (self.daemon_online || self.preview_generating, state) {
            (false, _) => ("Offline", 0xFF453AFF, 0xFF453A36),
            (true, Some(EngineState::Ready)) => ("Ready", 0x30D158FF, 0x30D15838),
            (true, Some(EngineState::Generating)) => ("Generating", 0x64D2FFFF, 0x64D2FF38),
            (true, Some(EngineState::LoadingWeights)) => ("Loading", 0xFFD60AFF, 0xFFD60A36),
            (true, Some(EngineState::Error)) => ("Error", 0xFF453AFF, 0xFF453A36),
            _ => ("Idle", 0xE2E8F0BB, 0xFFFFFF20),
        };

        let is_loaded = matches!(
            state,
            Some(EngineState::Ready) | Some(EngineState::Generating)
        );
        let endpoint = format!("{}:{}", self.config.bind_host, self.config.bind_port);

        // Balanced smoked obsidian vibrancy over macOS NSVisualEffectView blur:
        // Preserves lush frosted desktop depth while ensuring razor-sharp text legibility.
        let backdrop = linear_gradient(
            180.0,
            linear_color_stop(rgba(0x0E1017DF), 0.0),
            linear_color_stop(rgba(0x090A0FEE), 1.0),
        );

        div()
            .relative()
            .flex()
            .flex_col()
            .w(px(WINDOW_WIDTH))
            .h(px(WINDOW_HEIGHT))
            .overflow_hidden()
            .font_family(SharedString::from(".AppleSystemUIFont"))
            .bg(backdrop)
            .text_color(rgba(0xFFFFFFFF))
            // Seamless macOS Titlebar Row (fixed 52px)
            .child(
                div()
                    .h(px(52.0))
                    .flex_shrink_0()
                    .pl(px(84.0))
                    .pr(px(22.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(rgba(0xFFFFFF14))
                    // Left: Crisp Brand Identity with Logo #1
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(9.0))
                            .child(
                                img(self.logo_image.clone())
                                    .w(px(24.0))
                                    .h(px(24.0))
                                    .rounded(px(6.0))
                                    .object_fit(ObjectFit::Contain),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_baseline()
                                    .gap(px(7.0))
                                    .child(
                                        div()
                                            .text_size(px(14.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgba(0xFFFFFFFF))
                                            .child("Gallop"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgba(0xCBD5E1BB))
                                            .child(
                                                snap.map(|s| {
                                                    if s.active_model_name.is_empty() {
                                                        "Local Engine".to_string()
                                                    } else {
                                                        s.active_model_name.clone()
                                                    }
                                                })
                                                .unwrap_or_else(|| "Local Engine".to_string()),
                                            ),
                                    ),
                            ),
                    )
                    // Center: Apple Segmented View Switcher
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .p(px(2.5))
                            .gap(px(2.0))
                            .rounded(px(10.0))
                            .bg(rgba(0x080A0F88))
                            .border_1()
                            .border_color(rgba(0xFFFFFF18))
                            .child(self.render_segmented_tab(
                                "tab-overview",
                                "Overview",
                                ActiveTab::Overview,
                                cx,
                            ))
                            .child(self.render_segmented_tab(
                                "tab-engine",
                                "Engine",
                                ActiveTab::Engine,
                                cx,
                            )),
                    )
                    // Right: Glowing Status Pill (halo gently breathes while generating)
                    .child({
                        let gen_pulse = if fx.is_visible() {
                            0.65 + 0.35 * (fx.pulse_t * 5.2).sin()
                        } else {
                            1.0
                        };
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .px(px(11.0))
                            .py(px(4.5))
                            .rounded(px(999.0))
                            .bg(rgba(0x161922C0))
                            .border_1()
                            .border_color(if fx.is_visible() {
                                hsla(0.535, 0.90, 0.72, 0.14 + 0.28 * fx.energy * gen_pulse)
                            } else {
                                rgba(0xFFFFFF1C).into()
                            })
                            .child(
                                div()
                                    .w(px(12.0))
                                    .h(px(12.0))
                                    .rounded(px(6.0))
                                    .bg(if fx.is_visible() {
                                        hsla(0.535, 0.96, 0.68, 0.20 + 0.24 * gen_pulse)
                                    } else {
                                        rgba(halo_color).into()
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(
                                        div()
                                            .w(px(6.0))
                                            .h(px(6.0))
                                            .rounded(px(3.0))
                                            .bg(rgba(dot_color)),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgba(0xFFFFFFFF))
                                    .child(status_label),
                            )
                    }),
            )
            // Fixed-Height Breathing Content Stage (560 - 52 - 56 = 452px, ZERO jump!)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .px(px(24.0))
                    .py(px(20.0))
                    .child(match self.active_tab {
                        ActiveTab::Overview => self
                            .render_overview(fx, is_generating, is_prefilling)
                            .into_any_element(),
                        ActiveTab::Engine => self.render_engine_tab(cx).into_any_element(),
                    }),
            )
            // Minimal Bottom Command Bar (fixed 56px)
            .child(
                div()
                    .h(px(56.0))
                    .flex_shrink_0()
                    .px(px(24.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_t_1()
                    .border_color(rgba(0xFFFFFF14))
                    .bg(rgba(0x090B1090))
                    // Left: Crisp Privacy + Silicon Badge
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded(px(3.0))
                                    .bg(rgba(0x30D158FF)),
                            )
                            .child(
                                div()
                                    .font_family(SharedString::from("SF Mono"))
                                    .text_size(px(11.5))
                                    .text_color(rgba(0xE2E8F0CC))
                                    .child(format!("{endpoint}  ·  M2 Max 38-Core  ·  Local Only")),
                            ),
                    )
                    // Right: Three Restrained Tactile Controls
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(Self::render_ghost_pill(
                                "dock-zeroize",
                                "Zeroize KV",
                                true,
                                |this, _, cx| {
                                    this.send_cmd(IpcRequest::PurgeAndZeroizeCache, cx)
                                },
                                cx,
                            ))
                            .child(Self::render_ghost_pill(
                                "dock-sync-pi",
                                "Sync Pi",
                                false,
                                |this, _, cx| this.send_cmd(IpcRequest::SyncPiAgentConfig, cx),
                                cx,
                            ))
                            .child(Self::render_ghost_pill(
                                "dock-sync-claude",
                                "Sync Claude",
                                false,
                                |this, _, cx| this.send_cmd(IpcRequest::SyncClaudeCodeConfig, cx),
                                cx,
                            ))
                            .child(if !self.daemon_online {
                                Self::render_primary_pill(
                                    "dock-primary",
                                    "Start Engine",
                                    |this, _, cx| match this.client.spawn_daemon() {
                                        Ok(m) => this.show_toast(m, false, cx),
                                        Err(e) => this.show_toast(e, true, cx),
                                    },
                                    cx,
                                )
                                .into_any_element()
                            } else if is_loaded {
                                Self::render_primary_pill(
                                    "dock-primary",
                                    "Unload",
                                    |this, _, cx| this.send_cmd(IpcRequest::UnloadModel, cx),
                                    cx,
                                )
                                .into_any_element()
                            } else {
                                Self::render_primary_pill(
                                    "dock-primary",
                                    "Load Model",
                                    |this, _, cx| {
                                        let dir = this.config.model_dir.clone();
                                        this.send_cmd(IpcRequest::LoadModel { model_dir: dir }, cx);
                                    },
                                    cx,
                                )
                                .into_any_element()
                            }),
                    ),
            )
            // Upward-Opening Local Model Dropdown Overlay (root level so overflow_hidden never clips it)
            .when(
                self.model_dropdown_open && self.active_tab == ActiveTab::Engine,
                |parent| {
                    let models = self
                        .telemetry
                        .as_ref()
                        .map(|t| t.available_models.clone())
                        .unwrap_or_default();
                    let active_id = self
                        .telemetry
                        .as_ref()
                        .map(|t| t.active_model_id.clone())
                        .unwrap_or_default();
                    if models.is_empty() {
                        return parent;
                    }
                    let mut menu = div()
                        .id("model-dropdown-menu")
                        .absolute()
                        .left(px(44.0))
                        .bottom(px(124.0))
                        .w(px(340.0))
                        .rounded(px(12.0))
                        .bg(rgba(0x141720FA))
                        .border_1()
                        .border_color(rgba(0xFFFFFF28))
                        .shadow_lg()
                        .p(px(5.0))
                        .flex()
                        .flex_col()
                        .gap(px(2.0));

                    for (idx, m) in models.into_iter().enumerate() {
                        let is_act = m.is_active || m.id == active_id;
                        let m_id = m.id.clone();
                        let m_label = m.display_name.clone();
                        let size_label = format!("{:.1} GB", m.disk_size_mib as f32 / 1024.0);
                        let opt_id = SharedString::from(format!("model-opt-{idx}"));
                        menu = menu.child(
                            div()
                                .id(opt_id)
                                .px(px(10.0))
                                .py(px(7.0))
                                .rounded(px(8.0))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(8.0))
                                .bg(if is_act {
                                    rgba(0xFFFFFF22)
                                } else {
                                    rgba(0x00000000)
                                })
                                .hover(|s| s.bg(rgba(0xFFFFFF16)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.model_dropdown_open = false;
                                    if !is_act {
                                        this.send_cmd_async(
                                            IpcRequest::SelectModel {
                                                model_id: m_id.clone(),
                                            },
                                            format!("Switching to {m_label}..."),
                                            cx,
                                        );
                                    } else {
                                        cx.notify();
                                    }
                                }))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.0))
                                        .min_w_0()
                                        .flex_1()
                                        .child(
                                            div()
                                                .w(px(14.0))
                                                .flex_shrink_0()
                                                .text_size(px(11.5))
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgba(0x38BDF8FF))
                                                .child(if is_act { "✓" } else { "" }),
                                        )
                                        .child(
                                            div()
                                                .min_w_0()
                                                .overflow_hidden()
                                                .whitespace_nowrap()
                                                .text_ellipsis()
                                                .text_size(px(12.0))
                                                .font_weight(if is_act {
                                                    FontWeight::SEMIBOLD
                                                } else {
                                                    FontWeight::MEDIUM
                                                })
                                                .text_color(if is_act {
                                                    rgba(0xFFFFFFFF)
                                                } else {
                                                    rgba(0xE2E8F0E0)
                                                })
                                                .child(m.display_name),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .font_family(SharedString::from("SF Mono"))
                                        .text_size(px(10.5))
                                        .text_color(rgba(0x94A3B8CC))
                                        .child(size_label),
                                ),
                        );
                    }

                    parent
                        .child(
                            div()
                                .id("model-dropdown-backdrop")
                                .absolute()
                                .inset_0()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.model_dropdown_open = false;
                                    cx.notify();
                                })),
                        )
                        .child(menu)
                },
            )
            // Floating Overlay Toast (absolute positioned — NEVER shifts layout!)
            .when_some(self.toast.as_ref(), |parent, toast| {
                parent.child(
                    div()
                        .absolute()
                        .bottom(px(68.0))
                        .left(px(24.0))
                        .right(px(24.0))
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px(px(16.0))
                                .py(px(8.0))
                                .rounded(px(999.0))
                                .bg(if toast.is_error {
                                    rgba(0x3B1518F2)
                                } else {
                                    rgba(0x1C202DF2)
                                })
                                .border_1()
                                .border_color(if toast.is_error {
                                    rgba(0xFF453A88)
                                } else {
                                    rgba(0xFFFFFF2A)
                                })
                                .text_size(px(12.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(if toast.is_error {
                                    rgba(0xFFB4AEFF)
                                } else {
                                    rgba(0xFFFFFFFF)
                                })
                                .child(toast.message.clone()),
                        ),
                )
            })
    }
}

/// Set the native macOS Dock & App Switcher (`Cmd+Tab`) icon from the embedded PNG
/// so Gallop always displays Logo #1 whether launched as `Gallop.app` or via `cargo run`.
#[cfg(target_os = "macos")]
fn set_macos_dock_icon(png_bytes: &[u8]) {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use std::ffi::c_void;

    unsafe {
        let data: *mut AnyObject = msg_send![
            class!(NSData),
            dataWithBytes: png_bytes.as_ptr() as *const c_void,
            length: png_bytes.len()
        ];
        if data.is_null() {
            return;
        }
        let image_alloc: *mut AnyObject = msg_send![class!(NSImage), alloc];
        let image: *mut AnyObject = msg_send![image_alloc, initWithData: data];
        if image.is_null() {
            return;
        }
        let ns_app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        if !ns_app.is_null() {
            let _: () = msg_send![ns_app, setApplicationIconImage: image];
        }
        let _: () = msg_send![image, release];
    }
}

fn main() {
    Application::new().run(|cx: &mut App| {
        #[cfg(target_os = "macos")]
        set_macos_dock_icon(APP_ICON_PNG);

        let bounds = Bounds::centered(None, size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_background: WindowBackgroundAppearance::Blurred,
                is_resizable: false,
                titlebar: Some(TitlebarOptions {
                    title: None,
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(20.0), px(19.0))),
                }),
                ..Default::default()
            },
            |_, cx| cx.new(GallopControlCenter::new),
        )
        .expect("failed to open Gallop macOS Control Center");
    });
}
